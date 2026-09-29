"""Three ways to fold the per-(machine, seed) results table into one number, per
`2026-09-21-metrics-aggregation-and-the-oracle-row`: "per-machine results plus simple,
macro and micro aggregation, with sigma across machines and across seeds". The decision
names the three terms without defining them; this module's own operational reading is:

- **simple** — every (machine, seed) row is one independent sample. Plain mean/std over
  every row, machines and seeds both folded flat.
- **macro** — average each machine's own seeds first, then average those per-machine
  means. Every machine counts once, regardless of how many seeds ran on it — this is
  what makes Alves's separate "sigma across machines" and "sigma across seeds" possible to
  tell apart at all.
- **micro** — pool raw confusion counts (TP/FP/FN/TN, summed across every row) and derive
  one Precision/Recall/F1 from the pooled sums, the same number sklearn's own
  `average="micro"` gives from pooling raw predictions directly. Every timestep counts
  once, so a machine with more test data has proportionally more say.

AUROC/AUPRC have no micro form: they are threshold-free ranking metrics over each
detector's own score distribution, and pooling raw scores across independently-fit,
independently-scaled detectors is not a meaningful single ranking problem. They are
simple/macro only. F1_PA is likewise simple/macro only — a pooled PA-adjusted confusion
count would need per-segment information this table does not carry.
"""
import numpy as np
import pandas as pd

GROUP_KEYS = ["Scenario", "Model", "Threshold", "Threshold_Type"]
_RANKING_METRICS = ["AUROC", "AUPRC"]
_MEAN_METRICS = ["F1", "Precision", "Recall", "F1_PA", "Event_Recall", "Avg_Delay",
                 "Test_Normal_FPR"] + _RANKING_METRICS


def aggregate_results(df: pd.DataFrame) -> dict:
    """`df` is the concatenated per-run results table (`run.py`'s `all_results`, or any
    subset of `metrics.csv` rows) — one row per (machine, seed, scenario, model,
    threshold, threshold_type). Returns `{"simple": df, "macro": df, "micro": df}`.
    """
    return {
        "simple": _simple(df),
        "macro": _macro(df),
        "micro": _micro(df),
    }


def _present(df: pd.DataFrame, metrics: list) -> list:
    return [m for m in metrics if m in df.columns]


def _simple(df: pd.DataFrame) -> pd.DataFrame:
    metrics = _present(df, _MEAN_METRICS)
    agg = {m: ["mean", "std"] for m in metrics}
    grouped = df.groupby(GROUP_KEYS, dropna=False).agg(agg)
    grouped.columns = [f"{m}_Std" if stat == "std" else m for m, stat in grouped.columns]
    grouped["N_Rows"] = df.groupby(GROUP_KEYS, dropna=False).size()
    return grouped.reset_index()


def _macro(df: pd.DataFrame) -> pd.DataFrame:
    metrics = _present(df, _MEAN_METRICS)
    # Per-machine mean across its own seeds first...
    per_machine = df.groupby(GROUP_KEYS + ["Machine"], dropna=False)[metrics].mean()
    # ...then mean/std across machines, each one counted exactly once.
    agg = {m: ["mean", "std"] for m in metrics}
    grouped = per_machine.groupby(GROUP_KEYS, dropna=False).agg(agg)
    grouped.columns = [f"{m}_Std" if stat == "std" else m for m, stat in grouped.columns]
    grouped["N_Machines"] = per_machine.groupby(GROUP_KEYS, dropna=False).size()
    return grouped.reset_index()


def _micro(df: pd.DataFrame) -> pd.DataFrame:
    counts = _present(df, ["TP", "FP", "FN", "TN"])
    if not counts:
        return pd.DataFrame(columns=GROUP_KEYS + ["Precision", "Recall", "F1", "N_Rows"])

    pooled = df.groupby(GROUP_KEYS, dropna=False)[counts].sum()
    tp = pooled.get("TP", pd.Series(0, index=pooled.index))
    fp = pooled.get("FP", pd.Series(0, index=pooled.index))
    fn = pooled.get("FN", pd.Series(0, index=pooled.index))

    def _safe_div(a, b):
        return np.where(b > 0, a / b.replace(0, np.nan), 0.0)

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = np.where(
        (precision + recall) > 0, 2 * precision * recall / np.where(precision + recall > 0, precision + recall, 1),
        0.0,
    )

    out = pooled.reset_index()
    out["Precision"] = precision
    out["Recall"] = recall
    out["F1"] = f1
    out["N_Rows"] = df.groupby(GROUP_KEYS, dropna=False).size().values
    return out
