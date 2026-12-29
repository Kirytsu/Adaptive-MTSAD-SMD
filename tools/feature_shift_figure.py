"""Feature-shift heatmaps: daily feature means in fit standard deviations over fit | validation | test days.

Uses `tsad/analysis/shift.py::screen_periods` on the raw features (no detector is trained or read).
Supports a single-row layout (`1xN`) or a compact `2x2` grid when 4 machines are given.

Run: python tools/feature_shift_figure.py --machines 1-1,1-3,2-7,2-8 --out runs/thesis/figures/feature_shift_grid.png
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from tsad.analysis.shift import DAY, MIN_KEPT, day_means, days  # noqa: E402
from tsad.analysis.shift_plots import COLOUR_LIMIT, INK, PAPER, _bounds, _day_ticks, _period_names  # noqa: E402
from tsad.configs import load_preset  # noqa: E402
from tsad.data import load_smd_machine  # noqa: E402

DEFAULT_MACHINES = ["1-1", "1-3", "2-7", "2-8"]


def feature_grid(machine: str, val_fraction: float):
    """Daily feature mean matrix (features x days) in fit standard deviations, plus fit/val day counts."""
    d = load_smd_machine(machine)
    train = np.nan_to_num(d["train"]).astype(float)
    test = np.nan_to_num(d["test"]).astype(float)
    label = np.asarray(d["labels"])
    cut = int(len(train) * (1 - val_fraction))
    fit, val = train[:cut], train[cut:]
    mu, sd = fit.mean(0), fit.std(0)
    ok = sd > 0
    shown_scale = np.where(ok, sd, 1e-6)
    scaled = [(x - mu) / shown_scale for x in (fit, val, test)]
    f_days, _ = days(scaled[0], DAY)
    v_days, _ = days(scaled[1], DAY)
    t_days, kept = days(scaled[2], DAY, label == 0)
    shown = np.array(kept) >= MIN_KEPT
    n_all = len(ok)
    grid = np.hstack([day_means(f_days, n_all), day_means(v_days, n_all), day_means(t_days, n_all)])
    grid[:, len(f_days) + len(v_days) + np.flatnonzero(~shown)] = np.nan
    grid[~ok] = np.sign(np.round(grid[~ok], 6)) * 1e6
    return grid, ~ok, len(f_days), len(v_days)


def build_feature_shift_figure(machines: list[str], val_fraction: float | None = None,
                               layout: str = "auto") -> plt.Figure:
    """Build a multi-panel feature-shift heatmap (`layout`: 'auto', 'row', or '2x2')."""
    if val_fraction is None:
        val_fraction = load_preset("thesis").preprocess.val_fraction
    use_grid = (layout == "2x2") or (layout == "auto" and len(machines) == 4)
    panels = [(m, f"({chr(97 + k)}) Mesin {m}") for k, m in enumerate(machines)]
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#ffffff")

    if use_grid:
        rc = {
            **PAPER,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Calibri", "Arial"],
            "mathtext.fontset": "dejavusans",
            "font.size": 9.5, "axes.titlesize": 9.5, "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5, "ytick.labelsize": 6.8,
        }
        with plt.rc_context(rc):
            fig, axes = plt.subplots(2, 2, figsize=(8.85, 7.65))
            fig.subplots_adjust(left=0.065, right=0.885, top=0.955, bottom=0.085, wspace=0.145, hspace=0.355)
            for k, (ax, (machine, title)) in enumerate(zip(axes.flat, panels)):
                grid, const, n_fit, n_val = feature_grid(machine, val_fraction)
                n = grid.shape[1]
                im = ax.imshow(grid, aspect="auto", cmap=cmap, vmin=-COLOUR_LIMIT, vmax=COLOUR_LIMIT,
                               interpolation="nearest")
                ax.set_yticks(range(len(grid)))
                ax.set_yticklabels([f"{f + 1}*" if c else str(f + 1) for f, c in enumerate(const)], fontsize=6.7)
                ax.tick_params(axis="y", pad=2, length=2.5)
                ax.tick_params(axis="x", pad=2, length=3.0)
                _bounds(ax, n_fit, n_val)
                _day_ticks(ax, n)
                _period_names(ax, [(0, n_fit, "Fit"), (n_fit, n_val, "Val"), (n_fit + n_val, n - n_fit - n_val, "Uji")])
                ax.set_xlabel("Hari", labelpad=3)
                if k in (0, 2):
                    ax.set_ylabel("Fitur", labelpad=3)
                ax.text(0.5, -0.175, title, transform=ax.transAxes, ha="center", va="top", fontsize=9.8)

            cax = fig.add_axes([0.905, 0.14, 0.018, 0.75])
            bar = fig.colorbar(im, cax=cax, extend="both")
            bar.set_ticks([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
            bar.set_ticklabels(["\u22122,0", "\u22121,5", "\u22121,0", "\u22120,5", "0,0", "0,5", "1,0", "1,5", "2,0"])
            bar.set_label(r"SD dari rata-rata partisi $\mathit{fit}$", color=INK, fontsize=9.8, labelpad=6)
            bar.ax.tick_params(labelsize=8.8)
            return fig

    rc = {**PAPER, "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
          "xtick.labelsize": 8, "ytick.labelsize": 8}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, len(panels), figsize=(9.7, 6.0), layout="constrained", squeeze=False)
        for k, (ax, (machine, title)) in enumerate(zip(axes.flat, panels)):
            grid, const, n_fit, n_val = feature_grid(machine, val_fraction)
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
        bar = fig.colorbar(im, ax=axes, location="right", extend="both", fraction=0.02, aspect=40, pad=0.01)
        bar.set_label(r"SD dari rata-rata partisi $\mathit{fit}$", color=INK)
        return fig


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--machines", default=",".join(DEFAULT_MACHINES), help="comma-separated, in panel order")
    p.add_argument("--layout", choices=("auto", "row", "2x2"), default="auto")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    fig = build_feature_shift_figure(args.machines.split(","), layout=args.layout)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
