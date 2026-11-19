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

from tsad.reporting.figures import set_head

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
    strip.set_title(f"Shift: energy distance ke hari {ref} terdekat > energy distance terbesar antar hari {ref}", fontsize=10,
                    loc="left")
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#F5F5F5")
    im = ax.imshow(grid, aspect="auto", cmap=cmap, vmin=-COLOUR_LIMIT, vmax=COLOUR_LIMIT, interpolation="nearest")
    for a in (ax, strip):
        a.axvline(n_tr - 0.5, color="black", linewidth=1)
    ax.set_yticks(range(len(grid)), [str(f + 1) for f in range(len(grid))], fontsize=10)
    ticks = [i for i in range(n) if (i + 1) % 4 == 0]
    ax.set_xticks(ticks, [str(i + 1) for i in ticks], fontsize=10)
    ax.set_xlabel(f"Hari ({ref} | {cmp})", fontsize=11)
    ax.set_ylabel("Fitur", fontsize=11)
    bar = fig.colorbar(im, ax=ax, pad=0.02, extend="both")
    bar.set_label(f"Rata-rata harian (SD {ref})", fontsize=10)
    bar.ax.tick_params(labelsize=10)
    fig.suptitle(f"Mesin {machine} | {r['novel']} dari {r['n_test']} hari {cmp} dengan shift", fontsize=12,
                 fontweight="bold")
    fig.legend(handles=[Patch(color=c, label=l) for c, l in ((TRAIN, f"Hari {ref}"),
                                                              (TEST, f"Hari {cmp}"),
                                                              (SHIFTED, f"Hari {cmp} dengan shift"))],
               loc="outside lower center", ncol=3, fontsize=10, frameon=False)
    return fig


# Paper figures (`plot_machine`, `plot_overview`). Periods use categorical slots 1-3 of the dataviz reference palette,
# validated all-pairs on the light surface (CVD dE 9.2, normal-vision 24.0); aqua sits below 3:1 contrast, so every
# period is also named in text. Fit days are the neutral reference grey. The heatmap is a blue-white-red diverging map.
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
FIT_C, VAL_C, TEST_C, SHIFT_C = "#898781", "#1baf7a", "#2a78d6", "#eb6834"
PAPER = {"font.family": "sans-serif", "font.sans-serif": ["Calibri", "DejaVu Sans"], "mathtext.fontset": "custom",
         "mathtext.rm": "Calibri", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 11, "axes.edgecolor": INK, "axes.linewidth": 0.8,
         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "xtick.direction": "out",
         "ytick.direction": "out", "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.labelsize": 10,
         "ytick.labelsize": 10, "legend.frameon": False, "savefig.pad_inches": 0.2}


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
                fontsize=plt.rcParams["axes.labelsize"])


def plot_machine(machine, raw, score, model_name, class_name):
    """One machine for the paper. Left: each non-constant feature's daily mean in fit standard deviations, in feature
    order, over fit | validation | test days. Right: the reference model's score per validation and test day on
    normal windows (dot median, thick bar 25-75 %, thin line 5-95 %) against the validation 5-95 % band, with each test
    day's highest score on an anomalous window."""
    n_fit, n_val, n_test = len(raw["fit_scores"]), len(raw["val_scores"]), len(raw["test_scores"])
    n = n_fit + n_val + n_test
    x_val, x_test = np.arange(n_fit, n_fit + n_val), np.arange(n_fit + n_val, n)
    grid, feats = raw["grid"], raw["features"]
    big = {**PAPER, "font.size": 14, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13}   # printed at A4 width
    with plt.rc_context(big):
        fig, (ah, asc) = plt.subplots(1, 2, figsize=(13.0, 8.0), layout="constrained",
                                      gridspec_kw={"width_ratios": [1.35, 1.0]})
        fig.get_layout_engine().set(w_pad=0.12, h_pad=0.12, wspace=0.04)

        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#ffffff")
        im = ah.imshow(grid, aspect="auto", cmap=cmap, vmin=-COLOUR_LIMIT, vmax=COLOUR_LIMIT,
                       interpolation="nearest")
        const = raw["constant_in_fit"]
        names = [f"{f + 1}*" if c else str(f + 1) for f, c in zip(feats, const)]
        ah.set_yticks(range(len(grid)), names, fontsize=8)   # every feature, kept small so all 38 fit
        ah.set_ylabel("Fitur")
        _bounds(ah, n_fit, n_val)
        _day_ticks(ah, n)
        ah.set_xlabel("Hari")
        _period_names(ah, [(0, n_fit, "Fit"), (n_fit, n_val, "Val"), (n_fit + n_val, n_test, "Uji")])
        bar = fig.colorbar(im, ax=ah, extend="both", pad=0.015, fraction=0.04, aspect=30)
        bar.set_label("SD dari rata-rata periode fit", fontsize=14)
        bar.ax.tick_params(labelsize=13)

        lo, hi = score["band"]
        asc.axhspan(lo, hi, color=VAL_C, alpha=0.15, linewidth=0, label="validasi 5–95 %")
        q_val, q_test = score["val_percentiles"], score["test_percentiles"][:n_test]
        hit = score["shifted"][:n_test]
        test_c = np.where(hit, SHIFT_C, TEST_C)
        for x, q, c in ((x_val, q_val, VAL_C), (x_test, q_test, test_c)):
            asc.vlines(x, q[:, 0], q[:, 4], color=c, linewidth=0.8)
            asc.vlines(x, q[:, 1], q[:, 3], color=c, linewidth=3.2)
        asc.plot(x_val, q_val[:, 2], "o", ms=4.5, color=VAL_C, markeredgecolor="#ffffff", markeredgewidth=0.6,
                 label="hari validasi")
        asc.plot(x_test[~hit], q_test[~hit, 2], "o", ms=4.5, color=TEST_C, markeredgecolor="#ffffff",
                 markeredgewidth=0.6, label="hari pengujian, dalam band")
        asc.plot(x_test[hit], q_test[hit, 2], "D", ms=5, color=SHIFT_C, markeredgecolor=INK,
                 markeredgewidth=0.4, label="hari pengujian, luar band")
        amax = score["anomaly_max"][:n_test]
        asc.plot(x_test, amax, "_", ms=8, mew=1.4, color=INK, label="Puncak Anomali")
        if np.nanmin(np.r_[q_val[:, 0], q_test[:, 0], lo]) > 0:
            asc.set_yscale("log")
            asc.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=12))
            asc.yaxis.set_major_formatter(matplotlib.ticker.LogFormatterMathtext())
            asc.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        asc.axvline(n_fit + n_val - 0.5, color=INK, linewidth=0.8)
        _day_ticks(asc, n)
        asc.set_xlim(n_fit - 0.5, n - 0.5)
        asc.set_xlabel("Hari")
        asc.set_ylabel(f"Skor anomali {model_name}")
        _period_names(asc, [(n_fit, n_val, "Val"), (n_fit + n_val, n_test, "Uji")])
        fig.legend(*asc.get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=14,
                   handletextpad=0.4, columnspacing=1.8)

        fig.suptitle(f"{model_name} | Mesin {machine}", fontsize=16, fontweight="bold")
    return fig


VERDICT_FILL = {"Input + score shift": "#f4c3a8", "Score shift": "#b7d3f6", "Input shift": "#f6e3b0", "–": "#ffffff"}
SHIFTED_FILL, STILL_FILL = "#f6e3b0", "#ffffff"


def plot_overview(table, input_columns, score_columns, verdict_column, shifted):
    """One row per machine, as a bordered table in groups. Mesin. Input (vs fit): validation and test days whose raw
    features are novel against the fit days, as novel/days. Skor (vs validasi): per model, test days whose median score
    is outside that model's validation band, as out/days. A cell is shaded when its run rule fired (`shifted`, a boolean
    frame over those columns). Kesimpulan: which of the two moved. Every cell is written (identity never by colour
    alone)."""
    groups = [("Input (vs fit)", input_columns), ("Skor (vs validasi)", score_columns)]
    inner = [c for _, cols in groups for c in cols]
    columns = ["Mesin", *inner, verdict_column]
    widths = [0.9] + [1.0] * len(inner) + [1.9]
    left = np.r_[0.0, np.cumsum(widths)[:-1]]
    centre = left + np.array(widths) / 2
    total = float(sum(widths))
    n = len(table)
    with plt.rc_context(PAPER):
        fig, ax = plt.subplots(figsize=(1.45 * total, 0.27 * (n + 2) + 1.4), layout="constrained")

        def box(x, y, w, h, fill="#ffffff", lw=0.6):
            ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fill, edgecolor=INK, linewidth=lw))

        # header: Mesin and Kesimpulan span both rows; the groups sit over their columns
        for c, name in ((0, "Mesin"), (len(columns) - 1, "Kesimpulan")):
            box(left[c], -2.5, widths[c], 2)
            ax.text(centre[c], -1.5, name, ha="center", va="center", fontsize=11, fontweight="bold")
        x0 = left[1]
        for name, cols in groups:
            w = sum(widths[columns.index(c)] for c in cols)
            box(x0, -2.5, w, 1)
            ax.text(x0 + w / 2, -2, name, ha="center", va="center", fontsize=11, fontweight="bold")
            x0 += w
        for col in inner:
            c = columns.index(col)
            box(left[c], -1.5, widths[c], 1)
            ax.text(centre[c], -1, col, ha="center", va="center", fontsize=10)
        # body
        for r, (machine, row) in enumerate(table.iterrows()):
            for c, col in enumerate(columns):
                if col == "Mesin":
                    fill, v, muted = "#ffffff", str(machine), False
                elif col == verdict_column:
                    v = str(row[col])
                    fill, muted = VERDICT_FILL.get(v, "#ffffff"), v == "–"
                else:
                    v, on = str(row[col]), bool(shifted.loc[machine, col])
                    fill, muted = (SHIFTED_FILL if on else STILL_FILL), not on
                box(left[c], r - 0.5, widths[c], 1, fill)
                ax.text(centre[c], r, v, ha="center", va="center", fontsize=10, color=MUTED if muted else INK)
        # heavier lines around the table and between the groups
        for x in [left[1], left[1] + sum(widths[columns.index(c)] for c in groups[0][1]), left[-1]]:
            ax.plot([x, x], [-2.5, n - 0.5], color=INK, linewidth=1.4)
        ax.add_patch(plt.Rectangle((0, -2.5), total, n + 2, fill=False, edgecolor=INK, linewidth=1.4))
        ax.plot([0, total], [-0.5, -0.5], color=INK, linewidth=1.4)
        ax.set_xlim(-0.02, total + 0.02)
        ax.set_ylim(n - 0.48, -2.52)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
        fig.suptitle("Status Shift per Mesin", fontsize=16, fontweight="bold", y=1.05)
    return fig


def plot_screen(results):
    """One panel per machine; `results` is a list of (machine, screen result). Train days are grey, test days follow in
    time order, and the shaded band is the range of train scores: a test day above it is shifted."""
    fig, axes = plt.subplots(len(results), 1, figsize=(9, 3 * len(results)), layout="constrained", squeeze=False)
    for ax, (machine, r) in zip(axes[:, 0], results):
        n_tr = r["n_train"]
        ax.axhspan(0, r["band"], color="#BDBDBD", alpha=0.35, label="rentang pelatihan")
        ax.plot(range(1, n_tr + 1), r["train_scores"], "o", color="#616161", label="hari pelatihan")
        x_te = np.arange(n_tr + 1, n_tr + r["n_test"] + 1)
        shifted = r["test_scores"] > r["band"]
        ax.plot(x_te[~shifted], r["test_scores"][~shifted], "o", color=TEST, label="hari pengujian")
        ax.plot(x_te[shifted], r["test_scores"][shifted], "o", color=SHIFTED, label="hari pengujian dengan shift")
        ax.axvline(n_tr + 0.5, color="black", linewidth=0.8)
        ax.set_ylabel("Energy distance ke hari\npelatihan terdekat", fontsize=10)
        ax.tick_params(labelsize=10)
        ax.set_title(f"Mesin {machine} | {r['novel']} dari {r['n_test']} hari pengujian dengan shift",
                     fontsize=11, loc="left")
    axes[-1, 0].set_xlabel("Hari (pelatihan | pengujian)", fontsize=10)
    axes[0, 0].legend(fontsize=10, loc="upper left")
    return fig
