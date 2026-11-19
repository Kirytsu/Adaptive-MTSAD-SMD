"""The labelled ceiling: the best threshold the test split would have allowed.

Separate from the static policies because it is not a method — it reads the labels.
"""
from __future__ import annotations

import numpy as np

from .base import ThresholdPolicy, quantile_threshold


class OraclePolicy(ThresholdPolicy):
    """The labelled ceiling: the threshold maximising the composite F-score, the metric the
    thesis reports (point precision with point-adjusted recall, `tsad/evaluation/metrics.py`).

    Calibrated on the test split with its labels, which is the leak that makes it a
    ceiling rather than a method. It is the one policy that cannot use the validation
    split, because that split carries no anomalies to search over.
    """

    name = "best_f1"
    supervised = True

    def calibrate(self, val_scores, test_scores=None, test_labels=None) -> float:
        if test_scores is None or test_labels is None:
            raise ValueError("best_f1 is an oracle: it needs test scores and their labels")
        return self._set(search_best_f1(test_scores, test_labels, self.cfg.target_fpr))


def search_best_f1(test_scores: np.ndarray, test_labels: np.ndarray, target_fpr: float) -> float:
    """The threshold with the best composite F-score over every candidate on the precision-recall
    curve. The candidates are the ones CANDI searches (`reference/CANDI/threshold.py:34-38`), but
    the objective is the harmonic mean of point precision and point-adjusted recall: a segment
    counts as caught, with all its points, once any point in it is flagged, which at threshold th
    is when the segment's highest score is at least th."""
    from sklearn.metrics import precision_recall_curve

    scores = np.asarray(test_scores, dtype=np.float64).ravel()
    labels = np.asarray(test_labels, dtype=np.int32).ravel()
    valid = labels != -1
    y_valid, s_valid = labels[valid], scores[valid]

    if len(np.unique(y_valid)) < 2:
        return quantile_threshold(scores, target_fpr)

    precision, _, thresholds = precision_recall_curve(y_valid, s_valid)
    precision = precision[:-1]                      # the curve's last point (recall 0) has no threshold
    edges = np.diff(np.r_[0, (y_valid == 1).astype(np.int8), 0])
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    seg_max = np.array([s_valid[a:b].max() for a, b in zip(starts, ends)])
    seg_len = (ends - starts).astype(np.float64)
    order = np.argsort(seg_max)
    caught_from = np.r_[np.cumsum(seg_len[order][::-1])[::-1], 0.0]   # points in segments whose max >= seg_max[order][i]
    recall_pa = caught_from[np.searchsorted(seg_max[order], thresholds, side="left")] / seg_len.sum()
    composite = 2 * precision * recall_pa / (precision + recall_pa + 1e-12)
    best = int(np.argmax(composite))
    print(f"    [ORACLE] best composite F-score={composite[best]:.4f} @ th={thresholds[best]:.4f}")
    return float(thresholds[best])
