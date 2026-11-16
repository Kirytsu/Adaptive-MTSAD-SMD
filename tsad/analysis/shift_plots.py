"""Figures for the shift screen in `tsad/analysis/shift.py`. Each takes a screen result and returns the `Figure`; the caller
saves it. Sizes are for a paper column at 100 % scale: text is 9 pt or larger."""
from __future__ import annotations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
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


# Paper figures (`plot_machine`, `plot_overview`). Periods use categorical slots 1-3 of the dataviz reference palette,
# validated all-pairs on the light surface (CVD dE 9.2, normal-vision 24.0); aqua sits below 3:1 contrast, so every
# period is also named in text. Fit days are the neutral reference grey. The heatmap is a blue-white-red diverging map.
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
FIT_C, VAL_C, TEST_C, SHIFT_C = "#898781", "#1baf7a", "#2a78d6", "#eb6834"
PAPER = {"font.family": "sans-serif", "font.sans-serif": ["Calibri", "DejaVu Sans"], "mathtext.fontset": "custom",
         "mathtext.rm": "Calibri", "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": INK, "axes.linewidth": 0.8,
         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "xtick.direction": "out",
         "ytick.direction": "out", "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.labelsize": 9,
         "ytick.labelsize": 9, "legend.frameon": False, "savefig.pad_inches": 0.2}
VERDICT = {"shifted": "S", "not shifted": "N", "borderline": "B"}


def _bounds(ax, n_fit, n_val, colour=INK):
    for x in (n_fit - 0.5, n_fit + n_val - 0.5):
        ax.axvline(x, color=colour, linewidth=0.8)


def _day_ticks(ax, n):
    ticks = [i for i in range(n) if (i + 1) % 5 == 0]
    ax.set_xticks(ticks, [str(i + 1) for i in ticks])
    ax.set_xlim(-0.5, n - 0.5)


def _period_names(ax, spans):
    """Period names centred above the axes, one per span (first day, n days, name)."""
    for x0, k, name in spans:
        ax.text(x0 + k / 2 - 0.5, 1.012, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=9)


def plot_machine(machine, raw, score, model_name, class_name):
    """One machine for the paper. Left: each non-constant feature's daily mean in fit standard deviations, in feature
    order, over fit | validation | test days. Right: the reference model's score per validation and test day on
    normal windows (dot median, thick bar 25-75 %, thin line 5-95 %) against the validation 5-95 % band, with each test
    day's highest score on an anomalous window."""
    n_fit, n_val, n_test = len(raw["fit_scores"]), len(raw["val_scores"]), len(raw["test_scores"])
    n = n_fit + n_val + n_test
    x_val, x_test = np.arange(n_fit, n_fit + n_val), np.arange(n_fit + n_val, n)
    grid, feats = raw["grid"], raw["features"]
    with plt.rc_context(PAPER):
        fig, (ah, asc) = plt.subplots(1, 2, figsize=(12.0, 6.0), layout="constrained",
                                      gridspec_kw={"width_ratios": [1.35, 1.0]})
        fig.get_layout_engine().set(w_pad=0.12, h_pad=0.12, wspace=0.04)

        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#ffffff")
        im = ah.imshow(grid, aspect="auto", cmap=cmap, vmin=-COLOUR_LIMIT, vmax=COLOUR_LIMIT,
                       interpolation="nearest")
        const = raw["constant_in_fit"]
        ah.set_yticks(range(len(grid)), [f"{f + 1}*" if c else str(f + 1) for f, c in zip(feats, const)],
                      fontsize=7)
        ah.set_ylabel("Feature")
        _bounds(ah, n_fit, n_val)
        _day_ticks(ah, n)
        ah.set_xlabel("Day")
        _period_names(ah, [(0, n_fit, "Fit"), (n_fit, n_val, "Val."), (n_fit + n_val, n_test, "Test")])
        bar = fig.colorbar(im, ax=ah, extend="both", pad=0.015, fraction=0.04, aspect=30)
        bar.set_label("SD from the fit-period mean")
        bar.ax.tick_params(labelsize=8)

        lo, hi = score["band"]
        asc.axhspan(lo, hi, color=VAL_C, alpha=0.15, linewidth=0, label="validation 5–95 %")
        q_val, q_test = score["val_percentiles"], score["test_percentiles"][:n_test]
        hit = score["shifted"][:n_test]
        test_c = np.where(hit, SHIFT_C, TEST_C)
        for x, q, c in ((x_val, q_val, VAL_C), (x_test, q_test, test_c)):
            asc.vlines(x, q[:, 0], q[:, 4], color=c, linewidth=0.8)
            asc.vlines(x, q[:, 1], q[:, 3], color=c, linewidth=3.2)
        asc.plot(x_val, q_val[:, 2], "o", ms=4.5, color=VAL_C, markeredgecolor="#ffffff", markeredgewidth=0.6,
                 label="validation day")
        asc.plot(x_test[~hit], q_test[~hit, 2], "o", ms=4.5, color=TEST_C, markeredgecolor="#ffffff",
                 markeredgewidth=0.6, label="test day, inside band")
        asc.plot(x_test[hit], q_test[hit, 2], "D", ms=5, color=SHIFT_C, markeredgecolor=INK,
                 markeredgewidth=0.4, label="test day, outside band")
        amax = score["anomaly_max"][:n_test]
        asc.plot(x_test, amax, "_", ms=8, mew=1.4, color=INK, label="anomalous windows, daily max")
        if np.nanmin(np.r_[q_val[:, 0], q_test[:, 0], lo]) > 0:
            asc.set_yscale("log")
            asc.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=12))
            asc.yaxis.set_major_formatter(matplotlib.ticker.LogFormatterMathtext())
            asc.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        asc.axvline(n_fit + n_val - 0.5, color=INK, linewidth=0.8)
        _day_ticks(asc, n)
        asc.set_xlim(n_fit - 0.5, n - 0.5)
        asc.set_xlabel("Day")
        asc.set_ylabel(f"{model_name} anomaly score")
        _period_names(asc, [(n_fit, n_val, "Val."), (n_fit + n_val, n_test, "Test")])
        fig.legend(*asc.get_legend_handles_labels(), loc="outside lower center", ncol=5, fontsize=9,
                   handletextpad=0.4, columnspacing=1.8)

        fig.suptitle(f"SMD machine {machine}", fontsize=12)
    return fig


def plot_overview(table, columns, class_column):
    """One row per machine, one column per check, S/N written in every cell (identity never by colour alone).
    Columns named "Input ..." are grouped under the input shift, "Score ..." under the score shift."""
    cells = table[columns].to_numpy()
    names = [c.split(" ", 1)[1] for c in columns]
    names = [{"fit vs validation": "Validation", "fit vs test": "Test"}.get(c, c) for c in names]
    n_in = sum(c.startswith("Input") for c in columns)
    k = len(columns)
    with plt.rc_context(PAPER):
        fig, ax = plt.subplots(figsize=(9.0, 0.26 * len(table) + 1.6), layout="constrained")
        colour = np.where(cells == "S", 1.0, np.where(cells == "N", 0.0, np.nan))
        cmap = ListedColormap(["#f0efec", "#b7d3f6"])
        cmap.set_bad("#ffffff")
        ax.imshow(colour, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        for (r, c), v in np.ndenumerate(cells):
            ax.text(c, r, v, ha="center", va="center", fontsize=9, color=INK if v == "S" else MUTED,
                    fontweight="bold" if v == "S" else "normal")
        for c in range(k - 1):
            ax.axvline(c + 0.5, color="#ffffff", linewidth=1.5)
        ax.axvline(n_in - 0.5, color=INK, linewidth=0.8)
        for r in range(len(table) - 1):
            ax.axhline(r + 0.5, color="#ffffff", linewidth=1)
        for r in range(len(table)):
            ax.text(k - 0.5 + 0.25, r, table[class_column].iloc[r], ha="left", va="center", fontsize=9)
        ax.set_xticks(range(k), names)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(table)), table.index)
        ax.tick_params(length=0, pad=4)
        ax.tick_params(axis="x", labelsize=10)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.add_patch(plt.Rectangle((-0.5, -0.5), k, len(table), fill=False, edgecolor=INK, linewidth=0.8))
        ax.set_xlim(-0.5, k + 3.6)
        top = ax.get_xaxis_transform()
        for x0, x1, name in ((0, n_in - 1, "Input shift (vs fit period)"),
                             (n_in, k - 1, "Score shift (test vs validation)")):
            ax.annotate("", xy=(x0 - 0.4, 1.045), xytext=(x1 + 0.4, 1.045), xycoords=top, textcoords=top,
                        arrowprops=dict(arrowstyle="-", color=INK, linewidth=0.8))
            ax.text((x0 + x1) / 2, 1.05, name, transform=top, ha="center", va="bottom", fontsize=10)
        ax.text(k - 0.25, -0.62, "Class", ha="left", va="bottom", fontsize=10)
        fig.suptitle("Shift per SMD machine", fontsize=12)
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
