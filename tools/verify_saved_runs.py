"""Recompute every metrics.csv row under `runs/` from the run's own saved arrays.

Reads each artifact folder's label / prediction / anomaly_score `.npy` and compares the
recomputed Precision/Recall/F1, point-adjusted and event metrics, AUROC and AUPRC with the
CSV row, using the independent oracles in `tests/test_metrics_against_numpy.py`. A mismatch
means the CSV came from different code than the one that wrote the arrays (an old run) or
the metrics have a bug; it reads `runs/`, so it is a tool, not a test.

Run: python tools/verify_saved_runs.py
"""
import glob
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from test_metrics_against_numpy import ap, auroc, events, omni_pa, prf  # noqa: E402
sys.path.insert(0, str(ROOT))
from experiments.run_folder import read_metrics, row_artifact_name  # noqa: E402

RUNS = ROOT / "runs"

n_rows = mism = 0

for mp in sorted(glob.glob(str(RUNS / "**" / "metrics.csv"), recursive=True)):
    run = pathlib.Path(mp).parent
    df = read_metrics(mp)
    for _, r in df.iterrows():
        d = run / row_artifact_name(r.Scenario, r.TTA, r.Threshold)
        if not (d / "label.npy").exists():
            continue
        y = np.load(d / "label.npy").ravel(); p = np.load(d / "prediction.npy").ravel().astype(int)
        s = np.load(d / "anomaly_score.npy").ravel()
        m = y != -1; y, p, s = y[m].astype(int), p[m], s[m]
        pr, rc, f1, tp, fp, fn, tn = prf(y, p); ppr, prc, pf1, *_ = prf(y, omni_pa(y, p)); er, dl = events(y, p)
        want = {"Precision": pr, "Recall": rc, "F1": f1, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                "Precision_PA": ppr, "Recall_PA": prc, "F1_PA": pf1, "Avg_Delay": dl,
                "AUROC": auroc(y, s), "AUPRC": ap(y, s), "Flagged_per_Anomaly": p.sum() / y.sum(),
                "Test_Normal_FPR": p[y == 0].mean()}
        # The same checks under the headers of the current rows (`Evaluator.evaluate`); a row has one set or the other.
        want.update({"F1-score": f1, "Recall PA": prc, "Detection delay (min)": dl, "FPR": p[y == 0].mean(),
                     "Event recall": er})
        for k, v in want.items():
            if k not in r.index:
                continue
            n_rows += 1
            got = float(r[k])
            if not (np.isnan(got) and np.isnan(v)) and abs(got - v) > (6e-3 if k in ("Avg_Delay", "Detection delay (min)") else 6e-5 + 1e-4 * abs(v)):
                mism += 1; print(f"  {run.relative_to(RUNS)} {d.name} {k}: csv={got:.5f} recomputed={v:.5f}")
print(f"part 2: {n_rows} values from saved runs, {mism} mismatches")
