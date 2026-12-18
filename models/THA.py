"""Trace Hypothesis Aggregation (THA)."""

import math

import torch
import torch.nn as nn


def _sparse_keys(coords, spatial_shape):
    """Encode [batch, x, y, t] coordinates as integer keys for GPU lookup."""
    shape_x, shape_y, shape_t = [int(v) for v in spatial_shape]
    coords = coords.long()
    return (((coords[:, 0] * shape_x + coords[:, 1]) * shape_y + coords[:, 2]) * shape_t + coords[:, 3])


def sparse_lookup_indices(query_coords, source_coords, spatial_shape):
    """Check bounds so invalid coordinates cannot alias another row, frame or sample."""
    if source_coords.shape[0] == 0:
        return query_coords.new_full((len(query_coords),), -1, dtype=torch.long)
    valid = (query_coords[:, 0] >= 0)
    for axis, length in enumerate(spatial_shape, 1):
        valid &= (query_coords[:, axis] >= 0) & (query_coords[:, axis] < int(length))
    keys, order = torch.sort(_sparse_keys(source_coords, spatial_shape))
    queries = _sparse_keys(query_coords, spatial_shape)
    pos = torch.searchsorted(keys, queries).clamp_max(len(keys) - 1)
    return torch.where(valid & (keys[pos] == queries), order[pos], -1)


def sparse_nearest_lookup(query_coords, source_coords, source_features, spatial_shape):
    indices = sparse_lookup_indices(query_coords, source_coords, spatial_shape)
    valid = indices >= 0
    if not len(source_features):
        return source_features.new_zeros((len(indices), source_features.shape[1])), valid
    values = source_features[indices.clamp_min(0)]
    return values.masked_fill(~valid[:, None], 0), valid


class TraceHypothesisAggregation(nn.Module):
    def __init__(
        self,
        channels,
        spatial_shape,
        hypotheses=4,
        offsets=(-4, -2, 0, 2, 4),
        max_motion=2.0,
        temporal_penalty=0.05,
    ):
        super().__init__()
        self.channels = int(channels)
        self.spatial_shape = tuple(int(v) for v in spatial_shape)
        self.hypotheses = int(hypotheses)
        self.offsets = tuple(int(v) for v in offsets)
        self.max_motion = float(max_motion)
        self.temporal_penalty = float(temporal_penalty)
        coord_dim = 8
        self.coord_embed = nn.Sequential(nn.Linear(3, coord_dim), nn.ReLU(inplace=True))
        self.motion_head = nn.Linear(channels + coord_dim, hypotheses * 3)
        self.query_proj = nn.Linear(channels, channels, bias=False)
        self.sample_proj = nn.Linear(channels, channels, bias=False)
        self.value_proj = nn.Linear(channels, channels, bias=False)
        self.trace_gate = nn.Sequential(
            nn.Linear(channels * 2 + coord_dim, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, 1),
        )
        self.trace_out = nn.Linear(channels, channels, bias=False)
        nn.init.zeros_(self.trace_out.weight)

    def forward(self, sparse_tensor):
        features = sparse_tensor.features
        coords = sparse_tensor.indices.long()
        n = features.shape[0]
        if n == 0:
            raise RuntimeError("THA received an empty sparse tensor.")

        norm = features.new_tensor(
            [max(self.spatial_shape[0] - 1, 1), max(self.spatial_shape[1] - 1, 1), max(self.spatial_shape[2] - 1, 1)]
        )
        coord_embedding = self.coord_embed(coords[:, 1:].float() / norm)
        motion_raw = self.motion_head(torch.cat((features, coord_embedding), dim=1))
        motion_raw = motion_raw.view(n, self.hypotheses, 3)
        motion = self.max_motion * torch.tanh(motion_raw[:, :, :2])
        confidence = motion_raw[:, :, 2]

        offsets = features.new_tensor(self.offsets).view(1, 1, -1)
        query = coords.float().view(n, 1, 1, 4).expand(-1, self.hypotheses, len(self.offsets), -1).clone()
        query[:, :, :, 1] += offsets * motion[:, :, None, 0]
        query[:, :, :, 2] += offsets * motion[:, :, None, 1]
        query[:, :, :, 3] += offsets
        query = torch.round(query).long().view(-1, 4)
        sampled, valid = sparse_nearest_lookup(
            query, coords, features, sparse_tensor.spatial_shape
        )
        sampled = sampled.view(n, self.hypotheses, len(self.offsets), self.channels)
        valid = valid.view(n, self.hypotheses, len(self.offsets))

        q = self.query_proj(features)
        s = self.sample_proj(sampled)
        gamma = (q[:, None, None, :] * s).sum(dim=-1, dtype=torch.float32) / math.sqrt(self.channels)
        gamma = gamma - self.temporal_penalty * offsets.abs()
        gamma = gamma.masked_fill(~valid, -1e4)
        gamma_max = gamma.max(dim=2, keepdim=True).values
        weights = torch.exp((gamma - gamma_max).clamp(min=-40.0, max=20.0)) * valid.float()
        weights = weights / weights.sum(dim=2, keepdim=True).clamp_min(1e-6)

        reliability = confidence + (gamma * valid.float()).sum(dim=2) / valid.float().sum(dim=2).clamp_min(1.0)
        alpha = torch.softmax(reliability, dim=1)
        values = self.value_proj(sampled)
        trace_descriptor = (alpha[:, :, None, None] * weights[:, :, :, None] * values).sum(dim=(1, 2))
        trace_gate = torch.sigmoid(
            self.trace_gate(torch.cat((features, trace_descriptor, coord_embedding), dim=1))
        )
        updated = features + trace_gate * self.trace_out(trace_descriptor)
        return {
            "features": updated,
            "trace_descriptor": trace_descriptor,
            "trace_gate": trace_gate,
            "motion": motion,
            "alpha": alpha,
            "confidence": confidence,
            "coord_embedding": coord_embedding,
        }
