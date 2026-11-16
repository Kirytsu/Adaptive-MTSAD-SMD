"""Paper figures for train-to-test shift on SMD: input shift from the raw features, score shift from a run's saved scores.

Input shift: every validation and test day against the days the models are fit on (the first 1 - val_fraction of
train), `tsad/analysis/shift.py::screen_periods`. Score shift: a detector's S1 score on normal test windows against
its validation scores, `score_shift`. Nothing is refit; the scores are the run's `raw_scores_s1_<model>.npz`.

Writes under `runs/shift_paper/`:
  index.csv              one row per machine: every verdict, the class and the figure file
  scores.csv             the score check per machine and model
  fig_00_overview.png    every machine and check on one page
  fig_<NN>_<machine>.png one machine: (a) daily feature means, (b) input shift, (c) score shift of the reference model

Run: python tools/shift_figures.py --run thesis_v7/seed2023 --model mlp
"""
import argparse
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from tsad.analysis.shift import score_shift, screen_periods  # noqa: E402
from tsad.analysis.shift_plots import VERDICT, plot_machine, plot_overview  # noqa: E402
from tsad.config import RUNS_DIR  # noqa: E402
from tsad.configs import load_preset  # noqa: E402
from tsad.data import load_smd_machine  # noqa: E402

MACHINES = [f"1-{i}" for i in range(1, 9)] + [f"2-{i}" for i in range(1, 10)] + [f"3-{i}" for i in range(1, 12)]
MODELS = {"mlp": "MLP", "usad": "USAD", "pca": "PCA"}
SHORT = {"Isolation Forest": "IF"}


def shift_class(val_input, test_input, score):
    if test_input == "S":
        if score == "S":
            return "input and score shift"
        return "input shift from validation on, score holds" if val_input == "S" else "input shift, score holds"
    return "score drift, no input shift" if score == "S" else "no shift"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="thesis_v7/seed2023", help="run folder under runs/ holding SMD/<machine>/<model>/")
    p.add_argument("--model", default="mlp", choices=sorted(MODELS), help="reference model for the score panel")
    p.add_argument("--machine", default=",".join(MACHINES))
    args = p.parse_args()
    val_fraction = load_preset("thesis").preprocess.val_fraction
    run, out = RUNS_DIR / args.run / "SMD", RUNS_DIR / "shift_paper"
    out.mkdir(parents=True, exist_ok=True)
    rows, score_rows = [], []
    for k, machine in enumerate(args.machine.split(","), start=1):
        d = load_smd_machine(machine)
        train = np.nan_to_num(d["train"]).astype(float)
        cut = int(len(train) * (1 - val_fraction))
        raw = screen_periods(train[:cut], train[cut:], np.nan_to_num(d["test"]).astype(float), d["labels"])
        scores = {}
        for key, name in MODELS.items():
            f = run / machine / key / f"raw_scores_s1_{name}.npz"
            if f.exists():
                z = np.load(f)
                scores[key] = score_shift(z["val"], z["test"], z["label"])
                s = scores[key]
                score_rows.append(dict(machine=machine, model=key, shifted_days=s["novel"], days=s["days"],
                                       share=round(s["share"], 3), direction=s["direction"],
                                       verdict=VERDICT[s["verdict"]]))
        ref = scores[args.model]
        row = {"machine": machine, "Input fit vs validation": VERDICT[raw["val_verdict"]],
               "Input fit vs test": VERDICT[raw["test_verdict"]]}
        for key, name in MODELS.items():
            row[f"Score {SHORT.get(name, name)}"] = VERDICT[scores[key]["verdict"]] if key in scores else "–"
        row["class"] = shift_class(row["Input fit vs validation"], row["Input fit vs test"],
                                   VERDICT[ref["verdict"]])
        row.update(input_val_days=f"{raw['val_novel']}/{raw['val_days']}", input_val_p=raw["val_p"],
                   input_test_days=f"{raw['test_novel']}/{raw['test_days']}", input_test_p=raw["test_p"],
                   score_ref_days=f"{ref['novel']}/{ref['days']}", score_ref_direction=ref["direction"],
                   figure=f"fig_{k:02d}_{machine}.png")
        rows.append(row)
        fig = plot_machine(machine, raw, ref, MODELS[args.model], row["class"])
        fig.savefig(out / row["figure"], dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(machine, row["Input fit vs validation"], row["Input fit vs test"], VERDICT[ref["verdict"]],
              row["class"], flush=True)
    table = pd.DataFrame(rows).set_index("machine")
    table.to_csv(out / "index.csv")
    pd.DataFrame(score_rows).to_csv(out / "scores.csv", index=False)
    checks = [c for c in table.columns if c.startswith(("Input", "Score"))]
    fig = plot_overview(table, checks, "class")
    fig.savefig(out / "fig_00_overview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(table["class"].value_counts().to_string())


if __name__ == "__main__":
    main()
