"""Figures for the shift screen in `tsad/analysis/shift.py`. Each takes a screen result and returns the `Figure`; the caller
saves it. Sizes are for a paper column at 100 % scale: text is 9 pt or larger."""
from __future__ import annotations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

TRAIN, TEST, SHIFTED = "#9E9E9E", "#1E88E5", "#E53935"
COLOUR_LIMIT = 2   # the heatmap's colour range, in train standard deviations; larger values are clipped


def plot_heatmap(machine, r, periods=("train", "test")):
    """One machine: every feature against every day, train then test, rows in feature order and numbered from 1. Colour
    is the day's mean of the feature in train standard deviations; a feature constant in train is a blank row. The strip
    above marks train days, test days and shifted test days (a blank day was left out). `periods` names the two periods
    (`("first half", "second half")` when train is screened against itself)."""
    ref, cmp = periods
    n_tr, status = r["n_train"], r["status"]
    grid = np.full((r["n_features"], r["grid"].shape[1]), np.nan)
    grid[r["features"]] = r["grid"]
    n = grid.shape[1]
    fig, (strip, ax) = plt.subplots(2, 1, figsize=(7.6, 8.4), layout="constrained", sharex=True,
                                    gridspec_kw={"height_ratios": [0.6, 12]})
    strip.imshow(status[None, :], aspect="auto", cmap=ListedColormap([TRAIN, TEST, SHIFTED]), vmin=0, vmax=2,
                 interpolation="nearest")
    strip.set_yticks([])
    strip.set_title(f"Shifted: energy distance to nearest {ref} day > largest {ref}-to-{ref} distance", fontsize=9,
                    loc="left")
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#F5F5F5")
    im = ax.imshow(grid, aspect="auto", cmap=cmap, vmin=-COLOUR_LIMIT, vmax=COLOUR_LIMIT, interpolation="nearest")
    for a in (ax, strip):
        a.axvline(n_tr - 0.5, color="black", linewidth=1)
    ax.set_yticks(range(len(grid)), [str(f + 1) for f in range(len(grid))], fontsize=9)
    ticks = [i for i in range(n) if (i + 1) % 4 == 0]
    ax.set_xticks(ticks, [str(i + 1) for i in ticks], fontsize=9)
    ax.set_xlabel(f"Day ({ref} | {cmp})", fontsize=11)
    ax.set_ylabel("Feature", fontsize=11)
    bar = fig.colorbar(im, ax=ax, pad=0.02, extend="both")
    bar.set_label(f"Daily mean ({ref} SD)", fontsize=10)
    bar.ax.tick_params(labelsize=9)
    fig.suptitle(f"Machine {machine} | {r['novel']} of {r['n_test']} {cmp} days are shifted", fontsize=12,
                 fontweight="bold")
    fig.legend(handles=[Patch(color=c, label=l) for c, l in ((TRAIN, f"{ref.capitalize()} day"),
                                                              (TEST, f"{cmp.capitalize()} day"),
                                                              (SHIFTED, f"Shifted {cmp} day"))],
               loc="outside lower center", ncol=3, fontsize=9, frameon=False)
    return fig


def plot_screen(results):
    """One panel per machine; `results` is a list of (machine, screen result). Train days are grey, test days follow in
    time order, and the shaded band is the range of train scores: a test day above it is shifted."""
    fig, axes = plt.subplots(len(results), 1, figsize=(9, 3 * len(results)), layout="constrained", squeeze=False)
    for ax, (machine, r) in zip(axes[:, 0], results):
        n_tr = r["n_train"]
        ax.axhspan(0, r["band"], color="#BDBDBD", alpha=0.35, label="train range")
        ax.plot(range(1, n_tr + 1), r["train_scores"], "o", color="#616161", label="train day")
        x_te = np.arange(n_tr + 1, n_tr + r["n_test"] + 1)
        shifted = r["test_scores"] > r["band"]
        ax.plot(x_te[~shifted], r["test_scores"][~shifted], "o", color=TEST, label="test day")
        ax.plot(x_te[shifted], r["test_scores"][shifted], "o", color=SHIFTED, label="shifted test day")
        ax.axvline(n_tr + 0.5, color="black", linewidth=0.8)
        ax.set_ylabel("Energy distance to\nnearest train day", fontsize=10)
        ax.tick_params(labelsize=9)
        ax.set_title(f"Machine {machine} | {r['novel']} of {r['n_test']} test days are shifted (p = {r['p']:.3g})",
                     fontsize=11, loc="left")
    axes[-1, 0].set_xlabel("Day (train | test)", fontsize=10)
    axes[0, 0].legend(fontsize=9, loc="upper left")
    return fig
