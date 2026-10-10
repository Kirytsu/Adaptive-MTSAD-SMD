"""The labelled ceiling: the best threshold the test split would have allowed.

Separate from the static policies because it is not a method — it reads the labels.
"""
from __future__ import annotations

import numpy as np

from .base import ThresholdPolicy, quantile_threshold


class OraclePolicy(ThresholdPolicy):
    """The labelled ceiling: the threshold maximising raw F1 (no point adjustment), as CANDI's
    `best_f1` does.

    Calibrated on the test split with its labels, which is the leak that makes it a
    ceiling rather than a method. It is the one policy that cannot use the validation
    split — that split carries no anomalies to search over.
    """

    name = "best_f1"
    supervised = True

    def calibrate(self, val_scores, test_scores=None, test_labels=None) -> float:
        if test_scores is None or test_labels is None:
            raise ValueError("best_f1 is an oracle: it needs test scores and their labels")
        return self._set(search_best_f1(test_scores, test_labels, self.cfg.target_fpr))

def search_best_f1(test_scores: np.ndarray, test_labels: np.ndarray, target_fpr: float) -> float:
    """The threshold with the best raw F1 on the precision-recall curve, as CANDI picks it
    (`reference/CANDI/threshold.py:34-38`; M2N2's `get_best_static_threshold` also maximises
    raw F1, from the ROC counts, `reference/M2N2/utils/tools.py:77`)."""
    from sklearn.metrics import precision_recall_curve

    scores = np.asarray(test_scores, dtype=np.float64).ravel()
    labels = np.asarray(test_labels, dtype=np.int32).ravel()
    valid = labels != -1
    y_valid = labels[valid]

    if len(np.unique(y_valid)) < 2:
        return quantile_threshold(scores, target_fpr)

    precision, recall, thresholds = precision_recall_curve(y_valid, scores[valid])
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    best = int(np.argmax(f1[:-1]))  # the curve's last point (recall 0) has no threshold
    print(f"    [ORACLE] best F1={f1[best]:.4f} @ th={thresholds[best]:.4f}")
    return float(thresholds[best])
