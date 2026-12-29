"""Threshold comparison figure from saved artifacts, one per machine x model (never built at run time).

Reads `runs/<run-group>/seed<N>/SMD/<machine>/<model>/`: the frozen detector's `raw_scores_s1_<MODEL>.npz` (val) and
`s1_q95/anomaly_score.npy` (test scores), the S1 thresholds (q95, pot, best_f1) from `metrics.csv`, and the streaming
traces `s3_dspot/threshold_trace.npy` and `s3_rdspot/threshold_trace.npy` (older runs: `s3_dspot_recal/`). A missing trace skips that line.
Writes `threshold_comparison.png` into the model folder, or into --out when given.

Run: python tools/threshold_figures.py --run-group thesis --seed 2023 --machine 1-1 --model mlp
"""
import argparse
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from sklearn.metrics import precision_recall_curve

from tsad.config import RUNS_DIR  # noqa: E402
from experiments.run_folder import read_metrics  # noqa: E402
from tsad.reporting.figures import plot_threshold_comparison, threshold_scores  # noqa: E402

CONSTANTS = ["q95", "POT", "Best F1"]   # the S1 rows' Threshold values
STREAMING = {"DSPOT": "s3_dspot", "R-DSPOT": "s3_rdspot"}
OLD_NAMES = {"s3_rdspot": "s3_dspot_recal"}   # folder name in older runs
MODEL_NAMES = {"mlp": "MLP", "usad": "USAD", "pca": "PCA", "isolation_forest": "Isolation Forest", "lstm_ae": "LSTM-AE"}


def oracle_f1_threshold(scores, labels):
    """Best single static threshold maximizing window-level F1-score (no PA)."""
    keep = labels != -1
    y, s = labels[keep].astype(int), scores[keep].astype(float)
    pr, rc, th = precision_recall_curve(y, s)
    pr, rc = pr[:-1], rc[:-1]
    f1 = 2 * pr * rc / (pr + rc + 1e-12)
    best_th = float(th[int(np.argmax(f1))])
    return best_th, threshold_scores(labels, (scores >= best_th).astype(int))


def build(folder, machine, model):
    """The figure for one model folder, or None when its S1 artifacts are missing."""
    z = np.load(next(folder.glob("raw_scores_s1_*.npz")))
    test = np.load(folder / "s1_q95" / "anomaly_score.npy")
    label = np.load(folder / "s1_q95" / "label.npy")
    metrics = read_metrics(folder / "metrics.csv")
    value_col = "Threshold value" if "Threshold value" in metrics else "Threshold_Value"
    s1 = metrics[metrics["Scenario"] == "S1"].set_index("Threshold")[value_col]
    thresholds, scores = {}, {}
    for name in CONSTANTS:
        art = folder / f"s1_{name.lower().replace(' ', '_')}"
        if name in s1.index and (art / "prediction.npy").exists():
            thresholds[name] = float(s1[name])
            scores[name] = threshold_scores(label, np.load(art / "prediction.npy"))
        else:
            print(f"  {machine} {model}: no S1 {name}, line skipped")
    of1_th, of1_scores = oracle_f1_threshold(test, label)
    thresholds["Oracle F1"] = of1_th
    scores["Oracle F1"] = of1_scores
    for name, sub in STREAMING.items():
        if not (folder / sub).exists():
            sub = OLD_NAMES.get(sub, sub)
        trace, pred = folder / sub / "threshold_trace.npy", folder / sub / "prediction.npy"
        if trace.exists() and pred.exists():
            thresholds[name] = np.load(trace)
            scores[name] = threshold_scores(label, np.load(pred))
        else:
            print(f"  {machine} {model}: no threshold_trace.npy in {sub}, line skipped")
    meta = {"machine": machine, "model": MODEL_NAMES.get(model, model.upper())}
    return plot_threshold_comparison(z["val"], test, label, thresholds, scores, meta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-group", default="thesis")
    p.add_argument("--seed", type=int, default=2023)
    p.add_argument("--machine", default="all", help="comma list or all")
    p.add_argument("--model", default="all", help="comma list or all")
    p.add_argument("--out", default=None, help="write here instead of into the model folder")
    args = p.parse_args()
    root = RUNS_DIR / args.run_group / f"seed{args.seed}" / "SMD"
    machines = sorted(d.name for d in root.iterdir()) if args.machine == "all" else args.machine.split(",")
    for machine in machines:
        models = (sorted(d.name for d in (root / machine).iterdir() if d.is_dir())
                  if args.model == "all" else args.model.split(","))
        for model in models:
            folder = root / machine / model
            try:
                fig = build(folder, machine, model)
            except (FileNotFoundError, StopIteration) as e:
                print(f"{machine} {model}: skipped ({e})")
                continue
            if fig is None:
                continue
            dest = pathlib.Path(args.out) / f"threshold_comparison_{machine}_{model}.png" if args.out \
                else folder / "threshold_comparison.png"
            fig.savefig(dest, dpi=150)
            plt.close(fig)
            print("wrote", dest)


if __name__ == "__main__":
    main()
