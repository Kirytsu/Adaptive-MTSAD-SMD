"""The labelled ceiling: the best threshold the test split would have allowed.

Separate from the static policies because it is not a method — it reads the labels.
"""
from __future__ import annotations

import numpy as np

from .base import ThresholdPolicy


class OraclePolicy(ThresholdPolicy):
    """The labelled ceiling: the threshold maximising F1 after point adjustment.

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
    """Exhaustive search over ROC candidate thresholds for the best F1 after PA."""
    from sklearn.metrics import precision_recall_fscore_support, roc_curve

    from tsad.evaluation.metrics import point_adjustment

    scores = np.asarray(test_scores, dtype=np.float64).ravel()
    labels = np.asarray(test_labels, dtype=np.int32).ravel()
    valid = labels != -1
    y_valid = labels[valid]

    if len(np.unique(y_valid)) < 2:
        return float(np.quantile(scores, 1.0 - target_fpr, method="higher"))

    _, _, candidates = roc_curve(y_valid, scores[valid])
    if len(candidates) > 1000:
        candidates = np.unique(np.quantile(candidates, np.linspace(0, 1, 1000)))

    best_f1, best_th = -1.0, float(candidates[0])
    for th in candidates:
        raw = (scores >= th).astype(np.int32)
        if raw.sum() == 0:
            continue
        adjusted = point_adjustment(labels, raw)
        _, _, f1, _ = precision_recall_fscore_support(
            y_valid, adjusted[valid], average="binary", zero_division=0
        )
        if f1 > best_f1:
            best_f1, best_th = f1, float(th)
    print(f"    [ORACLE] best F1_PA={best_f1:.4f} @ th={best_th:.4f}")
    return best_th
