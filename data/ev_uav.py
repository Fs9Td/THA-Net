"""Load EV-UAV sequences, aggregate events and map each event to its voxel."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def voxelize(locations, polarity, size):
    """Group events by (x, y, t) and compute four features per voxel.

    Features are log count, mean polarity, and the mean and standard deviation
    of normalized event times relative to the center of the temporal bin.
    """
    cells = locations // np.asarray(size, dtype=np.int64)
    shape = tuple(cells.max(axis=0) + 1)
    keys = np.ravel_multi_index(cells.T, shape)
    unique, inverse, count = np.unique(keys, return_inverse=True, return_counts=True)
    coords = np.column_stack(np.unravel_index(unique, shape))
    t = ((locations[:, 2] % size[2]) + 0.5) / size[2] - 0.5
    mean_t = np.bincount(inverse, weights=t) / count
    var_t = np.bincount(inverse, weights=t * t) / count - mean_t ** 2
    mean_p = np.bincount(inverse, weights=2 * polarity - 1) / count
    features = np.column_stack((np.log1p(count), mean_p, mean_t, np.sqrt(var_t.clip(min=0))))
    return coords, features.astype(np.float32), inverse.astype(np.int64)


class EVUAVDataset(Dataset):
    def __init__(self, data_cfg, split):
        self.cfg = data_cfg
        self.files = sorted((Path(data_cfg["root"]).expanduser() / split).glob("*.npz"))
        if not self.files:
            raise FileNotFoundError("No EV-UAV data found in " + str(Path(data_cfg["root"]) / split))
        self.training = split == "train"

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        with np.load(path, allow_pickle=False) as data:
            loc = data["ev_loc"].astype(np.int64)
            events = data["evs_norm"].astype(np.float32)
        # Limit memory use during training. Keep all events in their original order for evaluation.
        limit = int(self.cfg["max_events"])
        if self.training and 0 < limit < len(loc):
            keep = np.sort(np.random.choice(len(loc), limit, replace=False))
            loc, events = loc[keep], events[keep]
        if self.training and self.cfg.get("augmentation", False):
            for axis, length in enumerate(self.cfg["resolution"]):
                if np.random.rand() < 0.5:
                    loc[:, axis] = int(length) - 1 - loc[:, axis]
        cells, features, inverse = voxelize(loc, events[:, 3], self.cfg["voxel_size"])
        return {
            "name": path.name, "locations": loc,
            "voxel_coords": cells, "voxel_features": features, "event_to_voxel": inverse,
            "labels": events[:, 4], "instance_ids": events[:, 5].astype(np.int64),
        }


def collate_ev_uav(samples):
    def with_batch(x, index):
        return torch.from_numpy(np.column_stack((np.full(len(x), index, dtype=np.int64), x)))

    offsets = np.cumsum([0] + [len(s["voxel_coords"]) for s in samples])
    return {
        "voxel_coords": torch.cat([with_batch(s["voxel_coords"], i) for i, s in enumerate(samples)]),
        "voxel_features": torch.from_numpy(np.concatenate([s["voxel_features"] for s in samples])),
        "event_coords": torch.cat([with_batch(s["locations"], i) for i, s in enumerate(samples)]),
        "event_to_voxel": torch.from_numpy(np.concatenate(
            [s["event_to_voxel"] + offsets[i] for i, s in enumerate(samples)]
        )),
        "labels": torch.from_numpy(np.concatenate([s["labels"] for s in samples])),
        "instance_ids": torch.from_numpy(np.concatenate([s["instance_ids"] for s in samples])),
        "batch_size": torch.tensor(len(samples)), "names": [s["name"] for s in samples],
    }
