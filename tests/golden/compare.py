"""Golden regression for the refactor: rerun a fixed configuration, diff its metrics against
the frozen CSV. A refactor step that moves any of these numbers has changed behaviour.

    python tests/golden/compare.py 1-4              # rerun, then diff
    python tests/golden/compare.py 1-4 --no-run     # diff the outputs already in runs/SMD/1-4
    python tests/golden/compare.py 2-1 --freeze     # rerun, then rewrite the golden CSV
    python tests/golden/compare.py 2-1 --freeze --no-run   # rewrite it from the current outputs

Baselines are per device: `smd_<machine>.csv` from a CPU run, `smd_<machine>_cuda.csv` from a
GPU run. A GPU differs from the CPU in the last digits, so each is only compared to its own.

The reruns are slow (minutes per machine), so this is not part of the unit tests. Seed 2023,
target FPR 0.005, detrend on: the configuration the golden CSVs were frozen from.
"""
import argparse
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
GOLDEN = pathlib.Path(__file__).resolve().parent
MODELS = "mlp,ae_lstm,ae_gru,usad,isolation_forest,pca"
COMMON = ["--preset", "m2n2", "--seed", "2023", "--target-fpr", "0.005", "--detrend", "on"]
RUNS = {
    "1-4": [["--scenario", "s1,s3", "--models", MODELS]],
    "2-1": [["--scenario", "s1,s3", "--models", MODELS],
            ["--scenario", "s2", "--models", "mlp", "--tta", "m2n2"]],
}
# The row labels each run above produces. `runs/` also holds rows from older runs of other
# configurations (S2+CANDI, the removed S4-PRED), which must not leak into the golden.
SCENARIOS = {"1-4": {"S1", "S3+DYN_DSPOT", "S3+DYN_NDT"},
             "2-1": {"S1", "S3+DYN_DSPOT", "S3+DYN_NDT", "S2+M2N2"}}
KEYS = ["Scenario", "Threshold", "Model"]
# Rates are rounded to 4 places in metrics.csv, counts are exact, delay is rounded to 2.
TOLERANCE = {"Avg_Delay": 1e-2, "TP": 0, "FP": 0, "FN": 0, "TN": 0}
VALUES = ["F1", "Precision", "Recall", "F1_PA", "AUROC", "AUPRC",
          "Event_Recall", "Avg_Delay", "TP", "FP", "FN", "TN"]


def collect(folder: pathlib.Path, machine: str) -> pd.DataFrame:
    """Every current-layout result row under `<folder>/<model>/.../metrics.csv` (a TTA run
    nests one level deeper than an offline one)."""
    frames = [pd.read_csv(f) for f in sorted(folder.rglob("metrics.csv"))]
    df = pd.concat(frames, ignore_index=True)
    keep = (df["Seed"] == 2023) & df["Target_FPR"].notna() & df["Scenario"].isin(SCENARIOS[machine])
    return df[keep][KEYS + VALUES]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("machine", choices=sorted(RUNS))
    ap.add_argument("--no-run", action="store_true", help="diff existing outputs, do not rerun")
    ap.add_argument("--freeze", action="store_true", help="write the golden CSV for this device, do not diff")
    ap.add_argument("--dir", type=pathlib.Path, help="folder of <model>/<tta>/metrics.csv "
                                                     "(default runs/SMD/<machine>)")
    args = ap.parse_args()
    folder = args.dir or ROOT / "runs" / "SMD" / args.machine
    suffix = "_cuda" if torch.cuda.is_available() else ""
    golden_csv = GOLDEN / f"smd_{args.machine}{suffix}.csv"

    if not args.no_run:
        for extra in RUNS[args.machine]:
            subprocess.run([sys.executable, "run.py", *COMMON, "--machine", args.machine, *extra],
                           cwd=ROOT, check=True)

    new = collect(folder, args.machine)
    if args.freeze:
        new.sort_values(KEYS).to_csv(golden_csv, index=False)
        print(f"froze {len(new)} rows to {golden_csv.relative_to(ROOT)}")
        return 0

    gold = pd.read_csv(golden_csv)
    merged = gold.merge(new, on=KEYS, how="outer", suffixes=("_gold", "_new"), indicator=True)
    bad = 0
    for _, r in merged[merged["_merge"] != "both"].iterrows():
        bad += 1
        print(f"  ROW {'missing from the run' if r['_merge'] == 'left_only' else 'not in golden'}: "
              f"{r['Scenario']} {r['Model']} {r['Threshold']}")
    for _, r in merged[merged["_merge"] == "both"].iterrows():
        for v in VALUES:
            g, n = r[f"{v}_gold"], r[f"{v}_new"]
            same = (pd.isna(g) and pd.isna(n)) or abs(g - n) <= TOLERANCE.get(v, 1e-4)
            if not same:
                bad += 1
                print(f"  {r['Scenario']} {r['Model']} {r['Threshold']} {v}: golden={g} new={n}")
    print(f"{args.machine}: {len(gold)} golden rows, {bad} difference(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
