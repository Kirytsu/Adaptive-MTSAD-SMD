"""Paper figures for train-to-test shift on SMD: input shift from the raw features, score shift from a run's saved scores.

Input shift: every validation and test day against the days the models are fit on (the first 1 - val_fraction of
train), `tsad/analysis/shift.py::screen_periods`. Score shift: a detector's S1 score on normal test windows against
its validation scores, `score_shift`. Nothing is refit; the scores are the run's `raw_scores_s1_<model>.npz`.

Writes under `runs/<--out>/` (default `runs/shift_paper/`):
  index.csv              one row per machine: the input novel days, each model's class and the figure file
  scores.csv             the score check per machine and model
  fig_00_overview.png    every machine and check on one page
  fig_<NN>_<machine>.png one machine: (a) daily feature means, (b) input shift, (c) score shift of the reference model

Run: python tools/shift_figures.py --run thesis/seed2023 --model mlp
"""
import argparse
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from tsad.analysis.shift import input_shift, score_shift, screen_periods, shift_class, verdict  # noqa: E402
from tsad.analysis.shift_plots import plot_machine, plot_overview  # noqa: E402
from tsad.config import RUNS_DIR  # noqa: E402
from tsad.configs import load_preset  # noqa: E402
from tsad.data import load_smd_machine  # noqa: E402

MACHINES = [f"1-{i}" for i in range(1, 9)] + [f"2-{i}" for i in range(1, 10)] + [f"3-{i}" for i in range(1, 12)]
MODELS = {"mlp": "MLP", "usad": "USAD", "pca": "PCA"}
SHORT = {"Isolation Forest": "IF"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="thesis/seed2023", help="run folder under runs/ holding SMD/<machine>/<model>/")
    p.add_argument("--model", default="mlp", choices=sorted(MODELS), help="reference model for the score panel")
    p.add_argument("--machine", default=",".join(MACHINES))
    p.add_argument("--out", default="shift_paper", help="output folder under runs/")
    args = p.parse_args()
    val_fraction = load_preset("thesis").preprocess.val_fraction
    run, out = RUNS_DIR / args.run / "SMD", RUNS_DIR / args.out
    out.mkdir(parents=True, exist_ok=True)
    rows, score_rows = [], []
    for k, machine in enumerate(args.machine.split(","), start=1):
        d = load_smd_machine(machine)
        train = np.nan_to_num(d["train"]).astype(float)
        cut = int(len(train) * (1 - val_fraction))
        raw = screen_periods(train[:cut], train[cut:], np.nan_to_num(d["test"]).astype(float), d["labels"])
        scores, classes = {}, {}
        moved = input_shift(raw)
        for key, name in MODELS.items():
            f = run / machine / key / f"raw_scores_s1_{name}.npz"
            if f.exists():
                z = np.load(f)
                s = scores[key] = score_shift(z["val"], z["test"], z["label"])
                classes[key] = shift_class(s, moved)
                score_rows.append(dict(machine=machine, model=key, **{"class": classes[key]},
                                       persistent_days=int(s["persistent"].sum()), longest_run=s["longest_run"],
                                       direction=s["direction"], out_of_band_days=s["novel"], days=s["days"],
                                       input_novel_days=raw["test_novel"]))
        ref = scores[args.model]
        row = {"machine": machine, "class": classes[args.model],
               "persistent_days": int(ref["persistent"].sum()), "longest_run": ref["longest_run"],
               "direction": ref["direction"], "input_novel_days": raw["test_novel"],
               "input_test_days": raw["test_days"],
               "input_novel_share": round(raw["test_novel"] / raw["test_days"], 3),
               "input_val_novel_days": raw["val_novel"], "input_val_days": raw["val_days"],
               "input_shift": moved,
               "Validasi": f"{raw['val_novel']}/{raw['val_days']}",
               "Pengujian": f"{raw['test_novel']}/{raw['test_days']}"}
        for key, name in MODELS.items():
            s = scores.get(key)
            row[SHORT.get(name, name)] = f"{s['novel']}/{s['days']}" if s else "–"
            row[f"{SHORT.get(name, name)} shifted"] = bool(s) and s["verdict"] == "shifted"
        row["Verdict"] = verdict(moved, any(s["verdict"] == "shifted" for s in scores.values()))
        row["figure"] = f"fig_{k:02d}_{machine}.png"
        rows.append(row)
        fig = plot_machine(machine, raw, ref, MODELS[args.model], row["class"])
        fig.savefig(out / row["figure"], dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(machine, row["Validasi"], row["Pengujian"], row["Verdict"], flush=True)
    table = pd.DataFrame(rows).set_index("machine")
    table.to_csv(out / "index.csv")
    pd.DataFrame(score_rows).to_csv(out / "scores.csv", index=False)
    models = [SHORT.get(n, n) for n in MODELS.values()]
    shifted = pd.DataFrame({"Validasi": table["input_shift"], "Pengujian": table["input_shift"],
                            **{m: table[f"{m} shifted"] for m in models}})
    fig = plot_overview(table, ["Validasi", "Pengujian"], models, "Verdict", shifted)
    fig.savefig(out / "fig_00_overview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(table["class"].value_counts().to_string())


if __name__ == "__main__":
    main()
