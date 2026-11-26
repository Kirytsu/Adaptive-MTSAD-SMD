"""Turns one scenario result into one row of metrics.csv.

The Evaluator does no measuring of its own: it assembles the metric functions into a row
and returns it; the caller records and prints it. Everything it receives is point-level.
"""
import numpy as np

from .metrics import classification_metrics, debug_metrics, ranking_metrics


NAN = float("nan")
# The timing columns of a row, in order; a cell fills the ones that apply to it and the rest stay NaN.
TIMING_COLUMNS = [
    "Train time (s)", "Validation time (s)",
    "Inference time (ms/timestep)", "Inference time (ms/timestep) max",
    "TTA update time (ms/update)", "TTA update time (ms/update) max", "TTA updates", "TTA time (ms/timestep)", "TTA time (ms/timestep) max",
    "Threshold update time (us/timestep)", "Threshold update time (us/timestep) max",
    "Recalibrations", "Recalibration time (s)",
]
# A refitting policy's attempts (`RDspotPolicy.recal_counts` key -> column): applied, refused and skipped, per trigger.
# Too low raises the threshold, too high lowers it. NaN on a row whose policy does not refit.
RECAL_COLUMNS = {
    "applied_too_low": "Refits applied (too low)", "applied_too_high": "Refits applied (too high)",
    "refused_too_low": "Refits refused (too low)", "refused_too_high": "Refits refused (too high)",
    "skipped_too_low": "Refits skipped (too low)", "skipped_too_high": "Refits skipped (too high)",
}
# The adapting cells' unit counts (S2, S4-gate). The unit is the one the strategy gates in: a position of a window for
# M2N2, a window for CANDI, so the counts and the ratios built on them compare only within one TTA method.
ADAPTATION_COUNTS = {
    "stream": "Stream units",                  # N: every unit the strategy judged
    "stream_anomalous": "Stream anomalous units",   # N_a
    "updated": "Update units",                 # U: the units the update learned from
    "updated_anomalous": "Update anomalous units",  # U_a
}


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
        threshold_type: str = "Static",
        tta: str = "None",
        anomaly_score_dim: np.ndarray = None,
        timing: dict | None = None,
        anomalies_trained_on: float = 0.0,
        update_ratio: float = 0.0,
        adaptation: dict | None = None,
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

        debug = debug_metrics(anomalies_trained_on, update_ratio)

        row = {
            "Scenario": scenario.upper(),
            "TTA": tta,
            "Threshold": threshold_method,
            "Threshold type": threshold_type,
            "Model": model_name,
            "Seed": int(seed),
            "Precision": round(cls["Precision"], 4),
            "Recall": round(cls["Recall"], 4),
            "F1-score": round(cls["F1"], 4),
            "Composite F-score": round(cls["F1_c_PA"], 4),
            "Recall PA": round(cls["Recall_PA"], 4),
            "Event recall": round(cls["Event_Recall"], 4),
            "Detection delay (min)": _round(cls["Avg_Delay"], 2),
            "Relative detection delay": _round(cls["Relative_Delay"], 4),
            # Raw confusion counts — what a micro-aggregation pools across machines,
            # rather than averaging each machine's own rate (`tsad/reporting/aggregate.py`).
            "TP": int(cls["TP"]), "FP": int(cls["FP"]), "FN": int(cls["FN"]), "TN": int(cls["TN"]),
            "AUPRC": _round(ranking["AUPRC"], 4),
            "AUROC": _round(ranking["AUROC"], 4),
            "Threshold value": round(float(threshold_value), 6),
            # Achieved against declared: the FPR the threshold actually let through on
            # normal test points, beside the one the row's policy aimed at (`cfg.threshold.target_fpr`, or an explicit qNN's own).
            "FPR": (round(float(np.mean(prediction[y_true == 0])), 4)
                    if np.any(y_true == 0) else 0.0),
            "Target FPR": self.target_fpr if target_fpr is None else target_fpr,
            "Anomaly contamination": _round(debug["Anomalies_Trained_On"], 4),
            "Update ratio": _round(debug["Update_Ratio"], 4),
            **_adaptation_columns(adaptation or {}),
            **{col: _round((timing or {}).get(col, NAN), 4) for col in TIMING_COLUMNS},
            **{col: (timing or {}).get(col, NAN) for col in RECAL_COLUMNS.values()},
        }

        return row


def _adaptation_columns(counts: dict) -> dict:
    """The adaptation counts and the three ratios beside "Anomaly contamination" (U_a / N_a) and "Update ratio" (U / N):
    "Update anomaly share" U_a / U, "Normal update ratio" (U - U_a) / (N - N_a), and "Stream anomaly share" N_a / N, the
    share an update that chose at random would carry. NaN where nothing adapts or a denominator is zero."""
    n, n_a = counts.get("stream", NAN), counts.get("stream_anomalous", NAN)
    u, u_a = counts.get("updated", NAN), counts.get("updated_anomalous", NAN)
    ratio = lambda a, b: _round(a / b, 4) if np.isfinite(a) and np.isfinite(b) and b > 0 else NAN
    return {
        **{column: counts.get(key, NAN) for key, column in ADAPTATION_COUNTS.items()},
        "Update anomaly share": ratio(u_a, u),
        "Normal update ratio": ratio(u - u_a, n - n_a),
        "Stream anomaly share": ratio(n_a, n),
    }


def _round(value, digits):
    """Keep NaN as NaN — a delay with nothing detected is not zero."""
    if value is None:
        return None
    return round(float(value), digits) if np.isfinite(value) else float("nan")
