"""The metric functions, each one a plain function of labels, predictions and scores.

Everything here is point-level: the caller has already expanded window decisions to
timesteps (`tsad.data.window.expand_windows`) or scored each window on its last row
(`PointAlignment.rows`), so a segment is a run of scored rows and a delay is a number of
rows.
"""
import numpy as np
from sklearn.metrics import auc, precision_recall_curve, precision_recall_fscore_support, roc_auc_score


def point_adjustment(y_true: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """OmniAnomaly-style point adjustment: one hit marks the whole segment.

    Reported alongside the raw numbers because the literature does, not because it is
    believed — see Kim et al., arXiv:2109.05257, on what it flatters.
    """
    predict = prediction.copy()
    for start, end in get_anomaly_segments(y_true):
        if np.any(predict[start:end] == 1):
            predict[start:end] = 1
    return predict


def get_anomaly_segments(y_true: np.ndarray) -> list[tuple[int, int]]:
    """Half-open [start, end) spans of contiguous 1s, ignoring any other value."""
    y_true = np.asarray(y_true)
    if len(y_true) == 0:
        return []
    binary = (y_true == 1).astype(np.int32)
    diff = np.diff(np.concatenate([[0], binary, [0]]))
    return list(zip(np.where(diff == 1)[0], np.where(diff == -1)[0]))


def event_metrics(y_true: np.ndarray, prediction: np.ndarray) -> dict:
    """Per-segment recall, and detection delay in timesteps from the segment's start.

    The delay is measured on the raw prediction and averaged over the segments that were
    detected at all; a missed segment is a miss, counted by `Event_Recall`, and scoring it
    as a maximal delay is what made the delay a restatement of the miss rate. With nothing
    detected there is no delay to report, so it is NaN rather than a number.
    """
    segments = get_anomaly_segments(y_true)
    if not segments:
        return {"Event_Recall": 1.0, "Avg_Delay": float("nan")}

    delays = []
    for start, end in segments:
        hits = np.flatnonzero(np.asarray(prediction[start:end]) == 1)
        if len(hits):
            delays.append(int(hits[0]))

    return {
        "Event_Recall": len(delays) / len(segments),
        "Avg_Delay": float(np.mean(delays)) if delays else float("nan"),
    }


def separation(y_true: np.ndarray, anomaly_score: np.ndarray) -> float:
    """How far the anomalous scores sit above the normal ones, in robust deviations.

    `(median_anomaly - median_normal) / (1.4826 * MAD_normal)`. The previous ratio of
    medians was undefined for signed scores — it flips sign or explodes when the normal
    median is near zero — while a standardised gap is shift-invariant and finite.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(anomaly_score, dtype=np.float64)
    normal, anomalous = scores[y_true == 0], scores[y_true == 1]
    if len(normal) == 0 or len(anomalous) == 0:
        return float("nan")
    median = float(np.median(normal))
    mad = float(np.median(np.abs(normal - median)))
    return (float(np.median(anomalous)) - median) / (1.4826 * mad + 1e-12)


def confusion_masks(y_true: np.ndarray, prediction: np.ndarray) -> dict:
    """Boolean TP/FP/FN/TN masks on the un-adjusted prediction — the one definition of
    which points count as which, shared by the counts, the plots and the per-feature
    attribution."""
    y_true = np.asarray(y_true).astype(np.int32)
    prediction = np.asarray(prediction).astype(np.int32)
    return {
        "TP": (prediction == 1) & (y_true == 1),
        "FP": (prediction == 1) & (y_true == 0),
        "FN": (prediction == 0) & (y_true == 1),
        "TN": (prediction == 0) & (y_true == 0),
    }


def confusion_counts(y_true: np.ndarray, prediction: np.ndarray) -> dict:
    """Raw TP/FP/FN/TN on the un-adjusted prediction — what a micro-average pools across
    machines: summing these first
    and deriving Precision/Recall/F1 from the sums is the same number sklearn's own
    `average="micro"` would give from the pooled predictions directly, without needing to
    hold every machine's raw arrays in memory at once."""
    return {name: int(np.sum(mask)) for name, mask in confusion_masks(y_true, prediction).items()}


def classification_metrics(y_true: np.ndarray, prediction: np.ndarray) -> dict:
    y_true = np.asarray(y_true).astype(np.int32)
    prediction = np.asarray(prediction).astype(np.int32)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, prediction, average="binary", zero_division=0
    )
    pa_pred = point_adjustment(y_true, prediction)
    pa_precision, pa_recall, pa_f1, _ = precision_recall_fscore_support(
        y_true, pa_pred, average="binary", zero_division=0
    )
    # On the raw prediction: point adjustment fills every segment from its first hit, so
    # a delay measured on it is zero by construction.
    event = event_metrics(y_true, prediction)
    # Point-wise precision with a segment-aware recall: point adjustment inflates precision, not recall.
    # F1_c is Garg et al.'s composite F-score (IEEE TNNLS 2021, arXiv 2109.11428, Eq. 5): recall over events.
    # F1_c_PA pairs the same precision with Recall_PA, recall over the points of the segments caught.
    hmean = lambda p, r: 2 * p * r / (p + r) if p + r > 0 else 0.0

    return {
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "Precision_PA": float(pa_precision),
        "Recall_PA": float(pa_recall),
        "F1_PA": float(pa_f1),
        "Event_Recall": event["Event_Recall"],
        "F1_c": float(hmean(precision, event["Event_Recall"])),
        "F1_c_PA": float(hmean(precision, pa_recall)),
        "Avg_Delay": event["Avg_Delay"],
        "PA_Prediction": pa_pred,
        **confusion_counts(y_true, prediction),
    }


def ranking_metrics(y_true: np.ndarray, anomaly_score: np.ndarray) -> dict:
    y_true = np.asarray(y_true).astype(np.int32)
    anomaly_score = np.asarray(anomaly_score, dtype=np.float32)
    if len(np.unique(y_true)) < 2:
        return {"AUPRC": np.nan, "AUROC": np.nan}
    # Trapezoid over the PR curve, as M2N2 (`utils/metrics.py:calculate_pr_auc`) and CANDI
    # (`predictor.py:149-150`) report it — not sklearn's step-wise `average_precision_score`,
    # so the number is the one their tables print.
    precision, recall, _ = precision_recall_curve(y_true, anomaly_score)
    return {
        "AUPRC": float(auc(recall, precision)),
        "AUROC": float(roc_auc_score(y_true, anomaly_score)),
    }


def debug_metrics(
    y_true: np.ndarray,
    prediction: np.ndarray,
    anomaly_score: np.ndarray,
    anomalies_trained_on: float = 0.0,
    update_ratio: float = 0.0,
) -> dict:
    """Diagnostics that explain a row without being part of the claim. The two shares that depend on the labels are taken per
    true anomaly, not per test window: anomalies are a few percent of the stream, so a share of all windows hides them."""
    y_true = np.asarray(y_true).astype(np.int32)
    prediction = np.asarray(prediction).astype(np.int32)
    anomaly_score = np.asarray(anomaly_score, dtype=np.float32)

    return {
        "Sep_Gap": separation(y_true, anomaly_score),
        # Share of the stream's anomalous windows the adaptation trained on (0 when nothing adapts).
        "Anomalies_Trained_On": float(anomalies_trained_on),
        # Share of all stream windows the adaptation trained on.
        "Update_Ratio": float(update_ratio),
        # Windows the threshold flagged per true anomalous window: 1 flags as many as there are anomalies, above 1 over-alarms.
        "Flagged_per_Anomaly": float(prediction.sum() / y_true.sum()) if y_true.sum() else float("nan"),
    }
