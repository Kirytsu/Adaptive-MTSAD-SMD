"""Train-to-test shift of SMD machines, from the data alone (no detector): see `tsad/analysis/shift.py`.

Writes, under `runs/shift/`: `screen.csv` (one row per machine), `screen_days.csv` (every day's score), `screen.png` (one
panel per machine, up to 8 machines) and `heatmap_<machine>.png` (one feature-by-day heatmap per machine).

Run: python tools/shift_report.py --machine 1-7,1-8,2-1,2-4,3-2

With `--train-halves` the same screen runs on train alone, its first half (split at the middle day) against its second
half: does train itself already shift? Files get a `_train` suffix (`screen_train.csv`, `heatmap_train_<machine>.png`, ...)
and the test-against-train files are left as they are. Train has no labels, so no rows are removed.
"""
import argparse
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from tsad.analysis.shift import DAY, screen  # noqa: E402
from tsad.analysis.shift_plots import plot_heatmap, plot_screen  # noqa: E402
from tsad.config import RUNS_DIR  # noqa: E402
from tsad.data import load_smd_machine  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--machine", default="1-7,1-8,2-1,2-4,3-2", help="comma-separated SMD machines")
parser.add_argument("--train-halves", action="store_true", help="screen train's second half against its first half")
args = parser.parse_args()
MAX_PANELS = 8
ARRAYS = ("train_scores", "test_scores", "grid", "features", "status")   # kept out of the one-row-per-machine table
out = RUNS_DIR / "shift"
out.mkdir(parents=True, exist_ok=True)
sfx, periods = ("_train", ("first half", "second half")) if args.train_halves else ("", ("train", "test"))
results = []
for machine in args.machine.split(","):
    d = load_smd_machine(machine)
    if args.train_halves:
        n_days = len(d["train"]) // DAY + (len(d["train"]) % DAY >= DAY // 2)   # as `days()` counts them
        cut = n_days // 2 * DAY
        ref, cmp = d["train"][:cut], d["train"][cut:]
        results.append((machine, screen(ref, cmp, np.zeros(len(cmp), int))))
    else:
        results.append((machine, screen(d["train"], d["test"], d["labels"])))
    fig = plot_heatmap(machine, results[-1][1], periods=periods)
    fig.savefig(out / f"heatmap{sfx}_{machine}.png", dpi=300)
    plt.close(fig)
    print(machine, results[-1][1]["verdict"], results[-1][1]["novel"], "of", results[-1][1]["n_test"], flush=True)
table = pd.DataFrame([{"machine": m, **{k: v for k, v in r.items() if k not in ARRAYS}}
                      for m, r in results])
table.round(5).to_csv(out / f"screen{sfx}.csv", index=False)
pd.DataFrame([{"machine": m, "split": s, "day": i + 1, "score": v, "band": r["band"]}
              for m, r in results for s, scores in ((periods[0], r["train_scores"]), (periods[1], r["test_scores"]))
              for i, v in enumerate(scores)]).round(5).to_csv(out / f"screen{sfx}_days.csv", index=False)
if len(results) <= MAX_PANELS and not args.train_halves:   # one panel per machine stops being readable beyond a handful
    fig = plot_screen(results)
    fig.savefig(out / "screen.png", dpi=150)
    plt.close(fig)
print(table.round(4).to_string(index=False))
