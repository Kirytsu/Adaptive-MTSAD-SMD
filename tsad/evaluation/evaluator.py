"""Turns one scenario result into one row of metrics.csv.

The Evaluator does no measuring of its own: it assembles the metric functions into a row
and returns it; the caller records and prints it. Everything it receives is point-level.
"""
import numpy as np

from .metrics import classification_metrics, debug_metrics, ranking_metrics


class Evaluator:
    def __init__(self, target_fpr: float):
        self.target_fpr = target_fpr

    def evaluate(
        self,
        model_name: str,
        y_true: np.ndarray,
        prediction: np.ndarray,
        anomaly_score: np.ndarray,
        threshold_value: float,
        scenario: str,
        threshold_method: str,
        threshold_type: str = "Unsupervised",
        anomaly_score_dim: np.ndarray = None,
        train_s: float = 0.0,
        update_s: float = 0.0,
        infer_ms: float = 0.0,
        anomalies_trained_on: float = 0.0,
        update_ratio: float = 0.0,
        seed: int = 0,
        target_fpr: float | None = None,
    ) -> dict:
        if np.any(y_true == -1):
            mask = y_true != -1
            y_true = y_true[mask]
            prediction = prediction[mask]
            anomaly_score = anomaly_score[mask]
            if anomaly_score_dim is not None:
                anomaly_score_dim = anomaly_score_dim[mask]

        cls = classification_metrics(y_true, prediction)
        ranking = ranking_metrics(y_true, anomaly_score)

        debug = debug_metrics(y_true, prediction, anomaly_score, anomalies_trained_on, update_ratio)

        row = {
            "Scenario": scenario.upper(),
            "Threshold": threshold_method,
            "Threshold_Type": threshold_type,
            "Model": model_name,
            "Seed": int(seed),
            "Precision": round(cls["Precision"], 4),
            "Recall": round(cls["Recall"], 4),
            "F1": round(cls["F1"], 4),
            "Precision_PA": round(cls["Precision_PA"], 4),
            "Recall_PA": round(cls["Recall_PA"], 4),
            "F1_PA": round(cls["F1_PA"], 4),
            "Event_Recall": round(cls["Event_Recall"], 4),
            "F1_c": round(cls["F1_c"], 4),
            "F1_c_PA": round(cls["F1_c_PA"], 4),
            "Avg_Delay": _round(cls["Avg_Delay"], 2),
            # Raw confusion counts — what a micro-aggregation pools across machines,
            # rather than averaging each machine's own rate (`tsad/reporting/aggregate.py`).
            "TP": cls["TP"], "FP": cls["FP"], "FN": cls["FN"], "TN": cls["TN"],
            "AUPRC": _round(ranking["AUPRC"], 4),
            "AUROC": _round(ranking["AUROC"], 4),
            **{k: (_round(v, 4) if isinstance(v, (float, int)) else v) for k, v in debug.items()},
            "Threshold_Value": round(float(threshold_value), 6),
            # Achieved against declared: the FPR the threshold actually let through on
            # normal test points, beside the one the row's policy aimed at (`cfg.threshold.target_fpr`, or an explicit qNN's own).
            "Test_Normal_FPR": (round(float(np.mean(prediction[y_true == 0])), 4)
                                if np.any(y_true == 0) else 0.0),
            "Target_FPR": self.target_fpr if target_fpr is None else target_fpr,
            "Train_s": round(train_s, 4),
            "Update_s": round(update_s, 4),
            "Infer_ms": round(infer_ms, 4),
        }

        return row


def _round(value, digits):
    """Keep NaN as NaN — a delay with nothing detected is not zero."""
    if value is None:
        return None
    return round(float(value), digits) if np.isfinite(value) else float("nan")
