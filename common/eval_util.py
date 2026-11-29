# ------------------------------------------------------------------------------
# Copyright (c) Microsoft
# Licensed under the MIT License.
# Modified from HFL-Net
# ------------------------------------------------------------------------------

"""Streaming mesh metrics and nearest-neighbor F-scores."""

import numpy as np
from scipy.spatial import cKDTree


class EvalUtil:
    """Accumulate mean vertex distance and PCK AUC without storing predictions."""

    def __init__(self, num_kp=778):
        self.num_kp = num_kp
        self.thresholds = np.linspace(0.0, 0.05, 100)
        self.count = 0
        self.distance_sum = 0.0
        self.pck_counts = np.zeros(100, dtype=np.float64)

    def feed(self, keypoint_gt, keypoint_vis, keypoint_pred):
        errors = np.linalg.norm(keypoint_gt - keypoint_pred, axis=-1)[
            np.asarray(keypoint_vis, dtype=bool)
        ]
        self.count += errors.size
        self.distance_sum += errors.sum(dtype=np.float64)
        self.pck_counts += (errors[:, None] <= self.thresholds).sum(axis=0)

    def state(self):
        return np.concatenate(([self.count, self.distance_sum], self.pck_counts))

    def load_state(self, state):
        self.count, self.distance_sum = state[:2]
        self.pck_counts = state[2:]

    def get_measures(self, val_min=0.0, val_max=0.05, steps=100):
        if (val_min, val_max, steps) != (0.0, 0.05, 100):
            raise ValueError(
                "The release evaluates PCK AUC at 100 thresholds from 0 to 5 cm."
            )
        pck = self.pck_counts / self.count
        auc = np.trapz(pck, self.thresholds) / 0.05
        return self.distance_sum / self.count, None, auc, pck, self.thresholds


def calculate_fscore(gt, pred, th=0.01):
    """F-score using the same strict distance threshold as the original evaluator."""
    if len(gt) == 0 or len(pred) == 0:
        return 0.0, 0.0, 0.0
    d_gt = cKDTree(pred).query(gt)[0]
    d_pred = cKDTree(gt).query(pred)[0]
    precision = float((d_gt < th).mean())
    recall = float((d_pred < th).mean())
    score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return score, precision, recall
