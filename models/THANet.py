"""THA-Net combines a sparse 3D U-Net with THA, PACM and PGTD."""

import math
from typing import Dict

import torch
import torch.nn as nn
import spconv.pytorch as spconv

from .PACM import PersistentActivityContextModeling
from .PGTD import PersistenceGatedTraceDecoding
from .THA import TraceHypothesisAggregation, sparse_lookup_indices


def _norm(channels):
    return nn.LayerNorm(channels)


class SparseResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, indice_key):
        super().__init__()
        self.conv1 = spconv.SubMConv3d(
            in_channels, out_channels, 3, padding=1, bias=False, indice_key=indice_key
        )
        self.bn1 = _norm(out_channels)
        self.conv2 = spconv.SubMConv3d(
            out_channels, out_channels, 3, padding=1, bias=False, indice_key=indice_key
        )
        self.bn2 = _norm(out_channels)
        self.skip = None
        if in_channels != out_channels:
            self.skip = spconv.SubMConv3d(
                in_channels, out_channels, 1, bias=False, indice_key=indice_key + "_skip"
            )
            self.skip_bn = _norm(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x.features
        y = self.conv1(x)
        y = y.replace_feature(self.relu(self.bn1(y.features)))
        y = self.conv2(y)
        y = y.replace_feature(self.bn2(y.features))
        if self.skip is not None:
            skip = self.skip(x)
            identity = self.skip_bn(skip.features)
        return y.replace_feature(self.relu(y.features + identity))


def _aligned_features(query, source):
    """Align skip features by coordinate, independent of the sparse backend ordering."""
    q = query.indices.long()
    s = source.indices.long()
    shape = query.spatial_shape
    source_keys = (((s[:, 0] * int(shape[0]) + s[:, 1]) * int(shape[1]) + s[:, 2]) * int(shape[2]) + s[:, 3])
    query_keys = (((q[:, 0] * int(shape[0]) + q[:, 1]) * int(shape[1]) + q[:, 2]) * int(shape[2]) + q[:, 3])
    sorted_keys, order = torch.sort(source_keys)
    pos = torch.searchsorted(sorted_keys, query_keys)
    valid = pos < sorted_keys.numel()
    safe = pos.clamp_max(max(sorted_keys.numel() - 1, 0))
    valid = valid & (sorted_keys[safe] == query_keys)
    aligned = query.features.new_zeros((q.shape[0], source.features.shape[1]))
    aligned[valid] = source.features[order[safe[valid]]]
    return aligned


class THANet(nn.Module):
    def __init__(self, config: Dict):
        super().__init__()
        model_cfg = config["model"]
        data_cfg = config["data"]
        self.input_channels = int(model_cfg.get("input_channels", 4))
        base = int(model_cfg.get("base_channels", 12))
        resolution = data_cfg.get("resolution", [346, 260])
        window_ms = int(data_cfg.get("window_ms", 8000))
        # Pad each axis to a multiple of 8 so every voxel has a parent after three stride-2 layers.
        self.input_spatial_shape = tuple(
            int(math.ceil(length / (8 * size))) * 8
            for length, size in zip([*resolution, window_ms], data_cfg["voxel_size"])
        )
        self.high_spatial_shape = tuple(length // 8 for length in self.input_spatial_shape)
        c1, c2, c3, c4 = base, base * 2, base * 4, int(model_cfg["bottleneck_channels"])
        self.stem = spconv.SparseSequential(
            spconv.SubMConv3d(self.input_channels, c1, 3, padding=1, bias=False, indice_key="stem"),
            _norm(c1),
            nn.ReLU(inplace=True),
        )
        self.enc1 = SparseResidualBlock(c1, c1, "enc1")
        self.down2 = spconv.SparseSequential(
            spconv.SparseConv3d(c1, c2, 3, stride=2, padding=1, bias=False, indice_key="down2"),
            _norm(c2),
            nn.ReLU(inplace=True),
        )
        self.enc2 = SparseResidualBlock(c2, c2, "enc2")
        self.down3 = spconv.SparseSequential(
            spconv.SparseConv3d(c2, c3, 3, stride=2, padding=1, bias=False, indice_key="down3"),
            _norm(c3),
            nn.ReLU(inplace=True),
        )
        self.enc3 = SparseResidualBlock(c3, c3, "enc3")
        self.down4 = spconv.SparseSequential(
            spconv.SparseConv3d(c3, c4, 3, stride=2, padding=1, bias=False, indice_key="down4"),
            _norm(c4),
            nn.ReLU(inplace=True),
        )
        self.enc4 = SparseResidualBlock(c4, c4, "enc4")

        self.tha = TraceHypothesisAggregation(
            c4,
            self.high_spatial_shape,
            hypotheses=int(model_cfg.get("motion_hypotheses", 4)),
            offsets=tuple(model_cfg.get("trace_offsets", [-4, -2, 0, 2, 4])),
            max_motion=float(model_cfg.get("max_motion", 2.0)),
            temporal_penalty=float(model_cfg.get("temporal_penalty", 0.05)),
        )
        self.pacm = PersistentActivityContextModeling(c4, self.high_spatial_shape)
        self.pgtd = PersistenceGatedTraceDecoding(
            c4,
            hidden=int(model_cfg.get("persistence_hidden", 64)),
            persistence_exponent=float(model_cfg.get("persistence_exponent", 1.5)),
        )

        self.inv4 = spconv.SparseSequential(
            spconv.SparseInverseConv3d(c4, c3, 3, indice_key="down4", bias=False),
            _norm(c3),
            nn.ReLU(inplace=True),
        )
        self.dec3 = SparseResidualBlock(c3, c3, "dec3")
        self.inv3 = spconv.SparseSequential(
            spconv.SparseInverseConv3d(c3, c2, 3, indice_key="down3", bias=False),
            _norm(c2),
            nn.ReLU(inplace=True),
        )
        self.dec2 = SparseResidualBlock(c2, c2, "dec2")
        self.inv2 = spconv.SparseSequential(
            spconv.SparseInverseConv3d(c2, c1, 3, indice_key="down2", bias=False),
            _norm(c1),
            nn.ReLU(inplace=True),
        )
        self.dec1 = SparseResidualBlock(c1, c1, "dec1")
        self.head = nn.Sequential(nn.Linear(c1, c1), nn.ReLU(inplace=True), nn.Linear(c1, 1))

    @staticmethod
    def _merge(up, skip):
        aligned = _aligned_features(up, skip)
        return up.replace_feature(up.features + aligned)

    def forward(self, sparse_input):
        input_coords = sparse_input.indices.long()
        x1 = self.enc1(self.stem(sparse_input))
        x2 = self.enc2(self.down2(x1))
        x3 = self.enc3(self.down3(x2))
        x4 = self.enc4(self.down4(x3))

        tha = self.tha(x4)
        pacm = self.pacm(tha["features"], x4.indices.long(), tha["trace_gate"])
        pgtd = self.pgtd(
            tha["features"], tha["trace_descriptor"], tha["trace_gate"], pacm["prior"], pacm["activity"]
        )
        x4 = x4.replace_feature(pgtd["features"])

        u3 = self._merge(self.inv4(x4), x3)
        u3 = self.dec3(u3)
        u2 = self._merge(self.inv3(u3), x2)
        u2 = self.dec2(u2)
        u1 = self._merge(self.inv2(u2), x1)
        u1 = self.dec1(u1)
        # Refine the trace response in Eq. (16), then apply the parent voxel reliability gate.
        parent = input_coords.clone()
        parent[:, 1:] = torch.div(parent[:, 1:], 8, rounding_mode="floor")
        index = sparse_lookup_indices(parent, x4.indices.long(), x4.spatial_shape)
        if (index < 0).any():
            raise RuntimeError("Missing parent voxel after downsampling. Check the input coordinates and grid dimensions.")
        if not torch.equal(u1.indices, sparse_input.indices):
            raise RuntimeError("The decoder did not restore the input voxel order.")
        refined_score = self.head(u1.features).float() + pgtd["trace_score"][index]
        probability = torch.sigmoid(refined_score) * pgtd["reliability"][index]
        return {
            "voxel_probability": probability, "high_coords": x4.indices,
            "input_to_high": index, "motion": tha["motion"], "alpha": tha["alpha"],
            "persistence": pgtd["persistence"], "activity": pacm["activity"],
        }
