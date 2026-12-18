"""Event segmentation and object detection metrics for EV-UAV.

Each update processes one complete sequence. Time slice boundaries, normalization
and 8-connected component counts follow the EV-UAV reference implementation.
https://github.com/ChenYichen9527/EV-UAV/blob/main/utils/eval.py
"""

import numpy as np
from scipy import ndimage


class EVUAVMetrics:
    def __init__(self, resolution=(346, 260), slice_ms=50, threshold=0.9, coverage_threshold=1e-4):
        self.width, self.height = resolution
        self.slice_ms = int(slice_ms)
        self.threshold = float(threshold)
        self.coverage_threshold = float(coverage_threshold)
        # Sequences, events, TP, FP, FN, hits, targets, false alarms, equivalent frames.
        self.counts = np.zeros(9, dtype=np.int64)

    def update(self, probabilities, labels, raw_coords, instance_ids):
        probs = np.asarray(probabilities, dtype=np.float32).reshape(-1)
        gt = np.asarray(labels).reshape(-1) > 0.5
        coords = np.asarray(raw_coords, dtype=np.int64)
        ids = np.asarray(instance_ids, dtype=np.int64).reshape(-1)
        if not (len(probs) == len(gt) == len(ids) and coords.shape == (len(gt), 3)):
            raise ValueError("Each event needs one prediction, label, instance ID and (x, y, t) coordinate.")
        if not np.isfinite(probs).all():
            raise ValueError("Event probabilities contain NaN or infinity.")

        # Count every event for segmentation, including events on slice boundaries.
        pred = probs >= self.threshold
        tp = np.count_nonzero(pred & gt)
        fp = np.count_nonzero(pred & ~gt)
        fn = np.count_nonzero(~pred & gt)

        # Pd and Fa exclude slice boundaries. The final partial slice contributes
        # detections and false alarms, but only full slices enter the Fa denominator.
        x, y, ts = coords.T
        n_frames = (ts.max() - ts.min()) // self.slice_ms
        frame, offset = np.divmod(ts, self.slice_ms)
        inside = (offset != 0) & (frame >= 0) & (frame <= n_frames)
        targets = inside & (ids != 0)
        pairs = np.column_stack((frame[targets], ids[targets]))
        unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
        correct = np.bincount(inverse, weights=(pred[targets] == gt[targets]))
        total = np.bincount(inverse, weights=gt[targets])
        hits = np.count_nonzero(correct / np.maximum(total, 1) >= self.coverage_threshold)

        # Project all false positives in a slice before counting connected components.
        false = inside & pred & ~gt
        alarms = 0
        for index in np.unique(frame[false]):
            selected = false & (frame == index)
            mask = np.zeros((self.height, self.width), dtype=np.uint8)
            np.add.at(mask, (y[selected], x[selected]), 1)
            alarms += ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))[1]
        self.counts += [1, len(gt), tp, fp, fn, hits, len(unique), alarms, n_frames]
        return pred, gt

    def compute(self):
        samples, events, tp, fp, fn, hits, targets, alarms, frames = map(int, self.counts)
        if not samples or not frames or not targets or not (tp + fn):
            raise ValueError("Evaluation requires valid time slices and foreground targets.")
        return {
            "IoU": 100.0 * tp / (tp + fp + fn),
            "ACC": 100.0 * tp / (tp + fn),
            "Pd": 100.0 * hits / targets,
            "Fa_1e-4": 1e4 * alarms / (frames * self.width * self.height),
            "threshold": self.threshold,
            "samples": samples,
            "events": events,
        }
