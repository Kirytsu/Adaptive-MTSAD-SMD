"""Feature-shift figures, each for one landscape page: the input-shift heatmap alone (daily feature means in fit standard deviations over fit | validation | test
days) for two machines per figure, side by side, with one shared colour bar. The grid is `tsad/analysis/shift.py::screen_periods`
on the raw features, the same grid as panel (a) of `tools/shift_figures.py`; no model is trained or read.

Run: python tools/feature_shift_figure.py --machines 1-1,1-3 --out <file.png>
"""
import argparse
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from tsad.analysis.shift import screen_periods  # noqa: E402
from tsad.analysis.shift_plots import COLOUR_LIMIT, INK, PAPER, _bounds, _day_ticks, _period_names  # noqa: E402
from tsad.configs import load_preset  # noqa: E402
from tsad.data import load_smd_machine  # noqa: E402



def grid_of(machine, val_fraction):
    d = load_smd_machine(machine)
    train = np.nan_to_num(d["train"]).astype(float)
    cut = int(len(train) * (1 - val_fraction))
    return screen_periods(train[:cut], train[cut:], np.nan_to_num(d["test"]).astype(float), d["labels"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--machines", required=True, help="comma-separated, in panel order")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    panels = [(m, f"({chr(97 + k)}) Mesin {m}") for k, m in enumerate(args.machines.split(","))]
    val_fraction = load_preset("thesis").preprocess.val_fraction
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#ffffff")
    with plt.rc_context({**PAPER, "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8}):
        fig, axes = plt.subplots(1, len(panels), figsize=(9.7, 6.0), layout="constrained", squeeze=False)
        for k, (ax, (machine, title)) in enumerate(zip(axes.flat, panels)):
            raw = grid_of(machine, val_fraction)
            grid, const = raw["grid"], raw["constant_in_fit"]
            n_fit, n_val = len(raw["fit_scores"]), len(raw["val_scores"])
            n = grid.shape[1]
            im = ax.imshow(grid, aspect="auto", cmap=cmap, vmin=-COLOUR_LIMIT, vmax=COLOUR_LIMIT,
                           interpolation="nearest")
            ax.set_yticks(range(len(grid)), [f"{f + 1}*" if c else str(f + 1) for f, c in enumerate(const)], fontsize=8)
            _bounds(ax, n_fit, n_val)
            _day_ticks(ax, n)
            _period_names(ax, [(0, n_fit, "Fit"), (n_fit, n_val, "Val"), (n_fit + n_val, n - n_fit - n_val, "Uji")])
            ax.set_title(title, loc="left", pad=16)
            ax.set_xlabel("Hari")
            if k == 0:
                ax.set_ylabel("Fitur")
            print(machine, "constant in fit:", [i + 1 for i, c in enumerate(const) if c])
        bar = fig.colorbar(im, ax=axes, location="right", extend="both", fraction=0.02, aspect=40, pad=0.01)
        bar.set_label("SD dari rata-rata periode fit", color=INK)
        fig.savefig(args.out, dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
