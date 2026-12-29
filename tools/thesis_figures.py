"""Generate all study evaluation, ablation, shift, and case-study figures into `runs/<run-group>/figures/`.

Output filenames reflect the analysis performed rather than document numbering:
  feature_shift_grid.png                       2x2 daily feature-shift heatmaps on representative machines
  daily_score_shift.png                        daily S1 score distributions with static POT and q95 lines
  seed_sensitivity.png                         3-seed F1-C delta ranges on the representative machines
  f1c_vs_fpr.png                               mean F1-C against mean FPR across models, thresholds, and TTA
  delta_s2_vs_s1.png                           paired F1-C and AUPRC deltas (S2 minus S1)
  delta_s3_vs_s1.png                           paired F1-C and F1-score deltas (S3 minus S1 POT)
  threshold_comparison_1-1_isolation_forest.png Isolation Forest threshold comparison on machine 1-1
  delta_s4_vs_s2.png                           paired F1-C and F1-score deltas (S4 minus S2 POT)
  s4_selection_vs_auprc.png                    normal selection coverage change and anomaly pass-through vs dAUPRC
  delta_s4_vs_s3_and_gate.png                  paired F1-C deltas (S4 minus S3) and selection interaction delta_m
  ablation_grad_clip_2-8.png                   MLP-AE CANDI DSPOT score timeline with vs without gradient clipping
  rdspot_decomposition.png                     hourly CUSUM vs daily refit contribution of R-DSPOT over DSPOT
  threshold_comparison_3-10_pca.png            PCA threshold comparison on machine 3-10
  shift_group_medians.png                      median F1-C, F1-score, and FPR deltas grouped by shift class
  case_study_<machine>.png                     3-panel S1/S3 + S2 + S4 timelines (1-1, 1-3, 2-7, 2-8, 3-4)
  operational_fp_burden.png                    mean FPR and FP hours/day across models and thresholds

Run: python tools/thesis_figures.py --run-group thesis --seed 2023
     python tools/thesis_figures.py --only seed_sensitivity,rdspot_decomposition
"""
from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import pathlib
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from tsad.config import DATA_DIR, RUNS_DIR  # noqa: E402
from tsad.evaluation.metrics import get_anomaly_segments, point_adjustment  # noqa: E402
from tsad.reporting.figures import THRESHOLD_LINESTYLE, THRESHOLD_STYLE  # noqa: E402
from tools.feature_shift_figure import build_feature_shift_figure  # noqa: E402
from tools.shift_figures import build_daily_score_shift  # noqa: E402
from tools.threshold_figures import build as build_threshold_comparison  # noqa: E402

GRP_COLOR = {"Score shift": "#E66101", "Validation shift": "#1BAF7A", "Normal": "#2A78D6"}
GRP_ORDER = ["Score shift", "Validation shift", "Normal"]
REP_MACHINES = ["1-1", "1-3", "2-7", "2-8", "3-4"]
SEED_CHECK_SEEDS = [2023, 2024, 2025]

BASE_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Calibri", "DejaVu Sans", "Arial"],
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.9,
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "text.color": "#111111",
    "legend.frameon": False,
}

REFIT_LOG_PAT = re.compile(r"\[R-DSPOT\]\s+step\s+(\d+):\s+(too_low|too_high)\s*->\s*threshold\s+([0-9.eE+-]+)")


def fmt_id(val: float, nd: int = 3, signed: bool = False) -> str:
    """Decimal comma formatting with standard half-up rounding."""
    q = Decimal(10) ** (-nd)
    d = Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP)
    if signed:
        if d == 0:
            s = f"{Decimal(0).quantize(q)}"
        elif d > 0:
            s = f"+{d}"
        else:
            s = f"\u2212{abs(d)}"
    else:
        s = f"\u2212{abs(d)}" if d < 0 else f"{d}"
    return s.replace(".", ",")


def id_thousands_fmt(x, pos=None) -> str:
    if abs(x - round(x)) < 1e-6:
        return f"{int(round(x)):,}".replace(",", ".")
    return fmt_id(x, 1)


def id_dec_fmt(nd: int = 2):
    def _f(x, pos=None):
        if abs(x) < 1e-12:
            return "0"
        return fmt_id(x, nd).rstrip("0").rstrip(",") if nd > 0 else str(int(round(x)))
    return mticker.FuncFormatter(_f)


def load_shift_groups(run_group_dir: pathlib.Path) -> dict[str, str]:
    """Derive per-machine shift groups (Score shift / Validation shift / Normal) from shift/index.csv."""
    idx_path = run_group_dir / "shift" / "index.csv"
    if not idx_path.exists():
        idx_path = RUNS_DIR / "shift_paper" / "index.csv"
    idx = pd.read_csv(idx_path, dtype={"machine": str})
    groups = {}
    for _, r in idx.iterrows():
        score_sh = any(str(r.get(c, "")).lower() == "true" for c in ("PCA shifted", "MLP shifted", "USAD shifted"))
        if score_sh:
            groups[r["machine"]] = "Score shift"
        else:
            vn, vd = map(int, str(r["Validasi"]).split("/"))
            groups[r["machine"]] = "Validation shift" if (vd > 0 and vn >= vd / 2) else "Normal"
    return groups


def threshold_scores(label, pred):
    label, pred = np.asarray(label), np.asarray(pred)
    keep = label != -1
    y, p = label[keep].astype(int), pred[keep].astype(int)
    hmean = lambda a, b: 2 * a * b / (a + b) if (a + b) > 0 else 0.0
    if not (y == 1).any() or not p.any():
        return 0.0, 0.0
    prec = float(p[y == 1].sum() / p.sum())
    rec = float(p[y == 1].mean())
    rec_pa = float(point_adjustment(y, p)[y == 1].mean())
    return hmean(prec, rec), hmean(prec, rec_pa)


def fp_hours_per_day(pred, label) -> float:
    label, pred = np.asarray(label), np.asarray(pred)
    fp = (pred.astype(int) == 1) & (label.astype(int) == 0)
    n_hours = len(fp) // 60
    if n_hours == 0:
        return 0.0
    hr_fp = fp[:n_hours * 60].reshape(n_hours, 60).any(axis=1)
    return float(hr_fp.sum() / (len(fp) / 1440.0))


def compute_oracle_f1(scores, labels):
    keep = labels != -1
    y, s = labels[keep].astype(int), scores[keep].astype(float)
    pr, rc, th = precision_recall_curve(y, s)
    pr, rc = pr[:-1], rc[:-1]
    f1 = 2 * pr * rc / (pr + rc + 1e-12)
    best_th = float(th[int(np.argmax(f1))])
    pred = (scores >= best_th).astype(int)
    f1_val, f1c_val = threshold_scores(labels, pred)
    fpr = float(pred[keep][y == 0].mean())
    fph = fp_hours_per_day(pred, labels)
    return best_th, f1_val, f1c_val, fpr, fph


def apply_symlog(ax, val, bottom, top):
    ref = val if len(val) else np.zeros(1)
    linthresh = max(float(np.quantile(ref, 0.9)), 1e-12)
    ax.set_yscale("symlog", linthresh=linthresh, linscale=2)
    lifted = bottom > 0.25 * linthresh
    b_adj = 0.95 * bottom if lifted else min(0.0, bottom)
    ax.set_ylim(b_adj, top)
    if lifted:
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(id_dec_fmt(2))
        ax.yaxis.set_minor_locator(mticker.NullLocator())


def parse_s3_refit_directions(run_smd_root: pathlib.Path, machines: list[str]) -> dict[tuple[str, str], set[str]]:
    """Map (machine, model_key) -> set of applied R-DSPOT trigger directions ({'too_low', 'too_high'})."""
    out: dict[tuple[str, str], set[str]] = {}
    for m in machines:
        for mkey in ("pca", "isolation_forest", "mlp", "usad"):
            lf = run_smd_root / m / mkey / "run_log_none.txt"
            dirs: set[str] = set()
            if lf.exists():
                for line in lf.read_text(encoding="utf-8", errors="replace").splitlines():
                    mm = REFIT_LOG_PAT.search(line)
                    if mm:
                        dirs.add(mm.group(2))
            out[(m, mkey)] = dirs
    return out


# -- Figure builders ----------------------------------------------------------------------------------------------------

def make_f1c_vs_fpr(df: pd.DataFrame, oracle_f1_means: dict, out_path: pathlib.Path):
    rc = {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
        "axes.edgecolor": "#444444", "axes.linewidth": 0.9,
        "xtick.color": "#111111", "ytick.color": "#111111",
        "text.color": "#111111", "legend.frameon": False,
    }
    colors = {
        "q95": "#1E88E5", "POT": "#F46D3B", "DSPOT": "#F5A600",
        "R-DSPOT": "#E87BA6", "Oracle F1-C": "#00A878", "Oracle F1": "#7B1FA2",
    }
    models = [("PCA", "(a) PCA"), ("Isolation Forest", "(b) Isolation Forest"),
              ("MLP", "(c) MLP-AE"), ("USAD", "(d) USAD")]
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.9), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.095, right=0.985, top=0.935, bottom=0.225, wspace=0.08, hspace=0.22)
        for ax, (mname, title) in zip(axes.ravel(), models):
            sub = df[df["Model"] == mname]
            ax.set_title(title, loc="left", fontsize=10.5, pad=5)
            ax.set_xscale("log")
            ax.set_xlim(0.002, 0.50)
            ax.set_ylim(0.0, 1.0)
            ax.set_xticks([0.003, 0.01, 0.03, 0.1, 0.3])
            ax.set_xticklabels(["0,003", "0,01", "0,03", "0,1", "0,3"], fontsize=9.5)
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_yticklabels(["0,0", "0,2", "0,4", "0,6", "0,8", "1,0"], fontsize=9.5)
            ax.xaxis.set_minor_locator(mticker.NullLocator())
            ax.grid(True, color="#E5E5E5", linewidth=0.7, zorder=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            for sc, th, cname in [("S1", "q95", "q95"), ("S1", "POT", "POT"),
                                  ("S3", "DSPOT", "DSPOT"), ("S3", "R-DSPOT", "R-DSPOT")]:
                g = sub[(sub["Scenario"] == sc) & (sub["Threshold"] == th)]
                if len(g):
                    ax.scatter(g["FPR"].mean(), g["Composite F-score"].mean(),
                               s=78, color=colors[cname], edgecolors="none", zorder=4)
            g_of1c = sub[(sub["Scenario"] == "S1") & (sub["Threshold"] == "Best F1")]
            if len(g_of1c):
                ax.scatter(g_of1c["FPR"].mean(), g_of1c["Composite F-score"].mean(),
                           s=72, marker="D", color=colors["Oracle F1-C"],
                           edgecolors="white", linewidths=0.7, zorder=5)
            of1 = oracle_f1_means[mname]
            ax.scatter(of1["FPR"], of1["F1-C"], s=72, marker="D",
                       color=colors["Oracle F1"], edgecolors="white", linewidths=0.7, zorder=5)

            if mname in ("MLP", "USAD"):
                for sc, th in [("S2", "q95"), ("S2", "POT"), ("S4", "DSPOT"), ("S4", "R-DSPOT")]:
                    for tta, mk, sz, zo in [("M2N2", "o", 74, 5), ("CANDI", "^", 76, 6)]:
                        g = sub[(sub["Scenario"] == sc) & (sub["Threshold"] == th) & (sub["TTA"] == tta)]
                        if len(g):
                            ax.scatter(g["FPR"].mean(), g["Composite F-score"].mean(),
                                       s=sz, marker=mk, facecolors="white", edgecolors=colors[th],
                                       linewidths=1.9, zorder=zo)

        axes[0, 0].set_ylabel("F1-C", fontsize=10.5)
        axes[1, 0].set_ylabel("F1-C", fontsize=10.5)
        axes[1, 0].set_xlabel("FPR", fontsize=10.5)
        axes[1, 1].set_xlabel("FPR", fontsize=10.5)

        row1 = [
            Line2D([], [], marker="o", linestyle="none", markersize=8.0, color=colors["q95"], label="q95"),
            Line2D([], [], marker="o", linestyle="none", markersize=8.0, color=colors["POT"], label="POT"),
            Line2D([], [], marker="o", linestyle="none", markersize=8.0, color=colors["DSPOT"], label="DSPOT"),
            Line2D([], [], marker="o", linestyle="none", markersize=8.0, color=colors["R-DSPOT"], label="R-DSPOT"),
            Line2D([], [], marker="D", linestyle="none", markersize=7.2, color=colors["Oracle F1-C"], label="Oracle F1-C"),
            Line2D([], [], marker="D", linestyle="none", markersize=7.2, color=colors["Oracle F1"], label="Oracle F1"),
        ]
        row2 = [
            Line2D([], [], marker="o", linestyle="none", markersize=7.8, color="#4A4A4A", label="model statis (S1, S3)"),
            Line2D([], [], marker="o", linestyle="none", markersize=7.8, markerfacecolor="white",
                   markeredgecolor="#4A4A4A", markeredgewidth=1.9, label="TTA M2N2 (S2, S4)"),
            Line2D([], [], marker="^", linestyle="none", markersize=8.0, markerfacecolor="white",
                   markeredgecolor="#4A4A4A", markeredgewidth=1.9, label="TTA CANDI (S2, S4)"),
        ]
        leg1 = fig.legend(handles=row1, loc="lower center", bbox_to_anchor=(0.54, 0.068), ncol=6,
                          fontsize=9.2, columnspacing=1.0, handletextpad=0.3)
        fig.add_artist(leg1)
        fig.legend(handles=row2, loc="lower center", bbox_to_anchor=(0.54, 0.008), ncol=3,
                   fontsize=9.0, columnspacing=1.3, handletextpad=0.35)

        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        print("wrote", out_path)


def make_paired_dist_figure(panels, shift_groups: dict[str, str], out_path: pathlib.Path,
                            figsize=(7.2, 5.75), group_dividers=None):
    """Split-lane 2x1 strip + IQR/median summary plot across all 28 machines."""
    rng = np.random.default_rng(2023)
    counts = {g: sum(1 for v in shift_groups.values() if v == g) for g in GRP_ORDER}
    with plt.rc_context(BASE_RC):
        fig, axes = plt.subplots(len(panels), 1, figsize=figsize)
        if len(panels) == 1:
            axes = [axes]
        n_rows = len(panels[0]["rows"])
        y_pos = np.arange(n_rows)

        for ax, p in zip(axes, panels):
            ax.axvline(0.0, color="#666666", linestyle="--", linewidth=0.95, zorder=1)
            ax.grid(True, axis="x", color="#EAEAEA", linewidth=0.75, zorder=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            all_vals = np.concatenate([s.dropna().values for _, s in p["rows"]])
            lo, hi = p.get("xlim", (None, None))
            span = max(all_vals.max() - all_vals.min(), 0.02)
            if lo is None:
                lo = min(all_vals.min() - 0.08 * span, -0.02 * span)
            if hi is None:
                hi = max(all_vals.max() + 0.28 * span, 0.05 * span)
            ax.set_xlim(lo, hi)

            for ri, (_, series) in enumerate(p["rows"]):
                if ri % 2 == 1:
                    ax.axhspan(ri - 0.48, ri + 0.48, color="#F7F7F7", zorder=0)
                for grp in GRP_ORDER:
                    ms = [m for m in series.index if shift_groups[m] == grp]
                    vals = series.loc[ms].values
                    jit = rng.uniform(-0.10, 0.10, size=len(vals))
                    ax.scatter(vals, np.full(len(vals), ri - 0.15) + jit, s=21,
                               color=GRP_COLOR[grp], alpha=0.82, edgecolors="white",
                               linewidths=0.35, zorder=3)
                q25, med, q75 = np.percentile(series.values, [25, 50, 75])
                y_sum = ri + 0.22
                ax.plot([q25, q75], [y_sum, y_sum], color="#333333", linewidth=1.65,
                        solid_capstyle="round", zorder=4)
                ax.scatter([med], [y_sum], s=26, marker="D", color="#111111",
                           edgecolors="white", linewidths=0.5, zorder=5)
                nd = p.get("nd", 3)
                ax.text(hi - 0.010 * (hi - lo), ri, fmt_id(med, nd, signed=True),
                        ha="right", va="center", fontsize=9.8, fontweight="bold",
                        color="#111111", bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.8),
                        zorder=6)

            ax.text(hi - 0.010 * (hi - lo), -0.58, "Median",
                    ha="right", va="bottom", fontsize=9.4, fontweight="bold", color="#555555")
            if group_dividers:
                for div in group_dividers:
                    ax.axhline(div, color="#C0C0C0", linewidth=0.9, linestyle="-", zorder=2)

            ax.set_yticks(y_pos)
            ax.set_yticklabels([r[0] for r in p["rows"]], fontsize=9.8)
            ax.invert_yaxis()
            ax.set_ylim(n_rows - 0.44, -0.60)
            ax.set_title(p["title"], loc="left", fontsize=10.6, fontweight="bold", pad=10)
            ax.set_xlabel(p["xlabel"], fontsize=10.0, labelpad=3)
            if p.get("xticks") is not None:
                ax.set_xticks(p["xticks"])
            ax.xaxis.set_major_formatter(id_dec_fmt(p.get("tick_nd", 2)))
            ax.tick_params(axis="x", labelsize=9.6)

        handles = [
            Line2D([], [], marker="o", linestyle="none", markersize=7.5, color=GRP_COLOR[g],
                   label=f"{g} (n = {counts[g]})")
            for g in GRP_ORDER
        ] + [
            Line2D([], [], marker="D", linestyle="-", linewidth=1.9, markersize=6.0,
                   color="#222222", label="Median & Q1\u2013Q3"),
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.58, -0.01), ncol=2,
                   fontsize=10.0, columnspacing=1.8, handletextpad=0.45)
        fig.subplots_adjust(left=0.255, right=0.985, top=0.945, bottom=0.14, hspace=0.38)
        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        print("wrote", out_path)


def make_seed_sensitivity(run_group_dir: pathlib.Path, out_path: pathlib.Path,
                          machines: list[str] = REP_MACHINES,
                          seeds: list[int] = SEED_CHECK_SEEDS, main_seed: int = 2023):
    """5-column x 22-row range plot of F1-C deltas across seeds on representative machines (non-PCA)."""
    frames = []
    for seed in seeds:
        for m in machines:
            for f in sorted((run_group_dir / f"seed{seed}" / "SMD" / m).glob("*/metrics.csv")):
                frames.append(pd.read_csv(f))
    df_all = pd.concat(frames, ignore_index=True)
    df_all["Machine"] = df_all["Machine"].astype(str)
    df_all["Seed"] = df_all["Seed"].astype(int)
    df_all["TTA"] = df_all["TTA"].fillna("None").astype(str)

    # 22 non-PCA confirmatory comparisons
    rows = (
        [(f"S2\u2212S1 | {'MLP-AE' if m=='MLP' else m} {a} ({th})", m, ("S2", a, th), ("S1", "None", th))
         for m in ("MLP", "USAD") for a in ("M2N2", "CANDI") for th in ("q95", "POT")]
        + [(f"S3\u2212S1 | {'IF' if m=='Isolation Forest' else ('MLP-AE' if m=='MLP' else m)} ({th})", m,
            ("S3", "None", th), ("S1", "None", "POT"))
           for m in ("Isolation Forest", "MLP", "USAD") for th in ("DSPOT", "R-DSPOT")]
        + [(f"S4\u2212S2 | {'MLP-AE' if m=='MLP' else m} {a} ({th})", m, ("S4", a, th), ("S2", a, "POT"))
           for m in ("MLP", "USAD") for a in ("M2N2", "CANDI") for th in ("DSPOT", "R-DSPOT")]
    )

    def val_at(m_id, seed, model, spec):
        sc, tta, th = spec
        sub = df_all[(df_all["Machine"] == m_id) & (df_all["Seed"] == seed) &
                     (df_all["Model"] == model) & (df_all["Scenario"] == sc) &
                     (df_all["TTA"] == tta) & (df_all["Threshold"] == th)]
        return float(sub["Composite F-score"].iloc[0]) if len(sub) else np.nan

    col_stable, col_flip = "#1BAF7A", "#E66101"
    with plt.rc_context(BASE_RC):
        fig, axes = plt.subplots(1, len(machines), figsize=(10.2, 6.2), sharey=True)
        fig.subplots_adjust(left=0.20, right=0.985, top=0.94, bottom=0.145, wspace=0.08)
        y_pos = np.arange(len(rows))

        for ci, (ax, m_id) in enumerate(zip(axes, machines)):
            ax.axvline(0.0, color="#888888", linestyle="--", linewidth=0.9, zorder=1)
            ax.grid(True, axis="x", color="#E6E6E6", linewidth=0.75, zorder=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            for div in (7.5, 13.5):
                ax.axhline(div, color="#C8C8C8", linewidth=0.9, zorder=1)

            for ri, (_, model, c_spec, b_spec) in enumerate(rows):
                ds = [val_at(m_id, s, model, c_spec) - val_at(m_id, s, model, b_spec) for s in seeds]
                d_main = ds[seeds.index(main_seed)]
                stable = all(np.sign(x) == np.sign(d_main) for x in ds)
                col = col_stable if stable else col_flip
                lo, hi = min(ds), max(ds)
                ax.plot([lo, hi], [ri, ri], color=col, linewidth=2.6, solid_capstyle="round", zorder=3)
                ax.scatter([d_main], [ri], s=36, color=col, edgecolors="#1A1A1A", linewidths=0.8, zorder=4)

            ax.set_title(f"Mesin {m_id}", fontsize=10.2, fontweight="bold", pad=7)
            ax.set_xlabel("\u0394F1-C", fontsize=9.4, labelpad=4)
            ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
            ax.xaxis.set_major_formatter(id_dec_fmt(2))
            ax.tick_params(axis="x", labelsize=8.8)

        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels([r[0] for r in rows], fontsize=8.8)
        axes[0].invert_yaxis()
        axes[0].set_ylim(len(rows) - 0.3, -0.7)

        handles = [
            Line2D([], [], marker="o", linestyle="-", linewidth=2.6, markersize=6.8,
                   color=col_stable, markeredgecolor="#1A1A1A", markeredgewidth=0.8, label="Stabil (3/3 seed)"),
            Line2D([], [], marker="o", linestyle="-", linewidth=2.6, markersize=6.8,
                   color=col_flip, markeredgecolor="#1A1A1A", markeredgewidth=0.8, label="Berubah tanda"),
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.56, 0.015), ncol=2,
                   fontsize=9.6, columnspacing=2.0, handletextpad=0.5)
        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        print("wrote", out_path)


def make_s4_selection_vs_auprc(run_smd_root: pathlib.Path, shift_groups: dict[str, str], out_path: pathlib.Path):
    """2-panel plot: (a) change in normal selection coverage and (b) dAnomaly pass-through vs dAUPRC (S4 R-DSPOT - S2 POT)."""
    machines = sorted(shift_groups.keys())
    counts = {g: sum(1 for v in shift_groups.values() if v == g) for g in GRP_ORDER}
    p_w, p_t = {}, {}
    for m in machines:
        wlbl = np.load(run_smd_root / m / "mlp" / "s1_q95" / "label.npy")
        p_w[m] = float((wlbl == 1).mean())
        tlbl = np.loadtxt(DATA_DIR / "SMD" / "test_label" / f"machine-{m}.txt", delimiter=",")
        p_t[m] = float((np.lib.stride_tricks.sliding_window_view(tlbl, 10) == 1).mean())

    def load_deltas(mkey, tta):
        drnl, dral, dauprc = {}, {}, {}
        pmap = p_t if tta == "M2N2" else p_w
        for m in machines:
            dfm = pd.read_csv(run_smd_root / m / mkey / "metrics.csv")
            r4 = dfm[(dfm["Scenario"] == "S4") & (dfm["TTA"] == tta) & (dfm["Threshold"] == "R-DSPOT")].iloc[0]
            r2 = dfm[(dfm["Scenario"] == "S2") & (dfm["TTA"] == tta) & (dfm["Threshold"] == "POT")].iloc[0]
            pa = pmap[m]
            rnl4 = (float(r4["Update ratio"]) - pa * float(r4["Anomaly contamination"])) / (1.0 - pa)
            rnl2 = (float(r2["Update ratio"]) - pa * float(r2["Anomaly contamination"])) / (1.0 - pa)
            drnl[m] = rnl4 - rnl2
            dral[m] = float(r4["Anomaly contamination"]) - float(r2["Anomaly contamination"])
            dauprc[m] = float(r4["AUPRC"]) - float(r2["AUPRC"])
        return pd.Series(drnl), pd.Series(dral), pd.Series(dauprc)

    configs = [
        ("MLP-AE M2N2", "mlp", "M2N2", "o"),
        ("MLP-AE CANDI", "mlp", "CANDI", "s"),
        ("USAD M2N2", "usad", "M2N2", "^"),
        ("USAD CANDI", "usad", "CANDI", "v"),
    ]
    data = {lbl: (*load_deltas(mk, tta), shape) for lbl, mk, tta, shape in configs}

    rng = np.random.default_rng(2023)
    with plt.rc_context(BASE_RC):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.75), gridspec_kw={"height_ratios": [1.0, 1.32]})
        fig.subplots_adjust(left=0.145, right=0.985, top=0.945, bottom=0.145, hspace=0.36)

        ax1.axvline(0.0, color="#666666", linestyle="--", linewidth=0.95, zorder=1)
        ax1.grid(True, axis="x", color="#EAEAEA", linewidth=0.75, zorder=0)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.set_xlim(-0.25, 1.05)
        ax1.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax1.xaxis.set_major_formatter(id_dec_fmt(1))

        for ri, (label, _, _, _) in enumerate(configs):
            series = data[label][0]
            if ri % 2 == 1:
                ax1.axhspan(ri - 0.48, ri + 0.48, color="#F7F7F7", zorder=0)
            for grp in GRP_ORDER:
                ms = [m for m in machines if shift_groups[m] == grp]
                vals = series.loc[ms].values
                jit = rng.uniform(-0.10, 0.10, size=len(vals))
                ax1.scatter(vals, np.full(len(vals), ri - 0.15) + jit, s=22,
                            color=GRP_COLOR[grp], alpha=0.84, edgecolors="white", linewidths=0.35, zorder=3)
            q25, med, q75 = np.percentile(series.values, [25, 50, 75])
            y_sum = ri + 0.22
            ax1.plot([q25, q75], [y_sum, y_sum], color="#333333", linewidth=1.7, solid_capstyle="round", zorder=4)
            ax1.scatter([med], [y_sum], s=28, marker="D", color="#111111", edgecolors="white", linewidths=0.5, zorder=5)
            ax1.text(1.035, ri, fmt_id(med, 3, signed=True), ha="right", va="center",
                     fontsize=9.6, fontweight="bold", color="#111111",
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.8), zorder=6)

        ax1.text(1.035, -0.58, "Median", ha="right", va="bottom", fontsize=9.2, fontweight="bold", color="#555555")
        ax1.axhline(1.5, color="#C0C0C0", linewidth=0.9, zorder=2)
        ax1.set_yticks(range(len(configs)))
        ax1.set_yticklabels([c[0] for c in configs], fontsize=9.6)
        ax1.invert_yaxis()
        ax1.set_ylim(len(configs) - 0.44, -0.60)
        ax1.set_title("(a) Perubahan Cakupan Seleksi Normal (S4 R-DSPOT \u2212 S2 POT)", loc="left",
                      fontsize=10.4, fontweight="bold", pad=10)
        ax1.set_xlabel("\u0394Rasio Normal Lolos (S4 R-DSPOT \u2212 S2 POT)", fontsize=9.8, labelpad=3)
        ax1.tick_params(axis="x", labelsize=9.4)

        ax2.axvline(0.0, color="#888888", linestyle="--", linewidth=0.9, zorder=1)
        ax2.axhline(0.0, color="#888888", linestyle="--", linewidth=0.9, zorder=1)
        ax2.grid(True, color="#EAEAEA", linewidth=0.75, zorder=0)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.set_xlim(-0.32, 0.58)
        ax2.set_ylim(-0.155, 0.088)
        ax2.set_xticks([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
        ax2.set_yticks([-0.15, -0.10, -0.05, 0.0, 0.05])
        ax2.xaxis.set_major_formatter(id_dec_fmt(1))
        ax2.yaxis.set_major_formatter(id_dec_fmt(2))

        for label, _, _, mk in configs:
            _, dral, dauprc, _ = data[label]
            for grp in GRP_ORDER:
                ms = [m for m in machines if shift_groups[m] == grp]
                sz = 34 if mk in ("o", "s") else 38
                ax2.scatter(dral.loc[ms].values, dauprc.loc[ms].values, s=sz, marker=mk,
                            color=GRP_COLOR[grp], alpha=0.84, edgecolors="white", linewidths=0.4, zorder=3)

        callouts = [
            ("3-7", "USAD M2N2", "3-7 (USAD M2N2)", (-0.175, 0.068)),
            ("3-10", "USAD CANDI", "3-10 (USAD CANDI)", (0.048, 0.068)),
            ("3-7", "MLP-AE M2N2", "3-7 (MLP-AE M2N2)", (-0.165, 0.032)),
            ("3-11", "MLP-AE M2N2", "3-11 (MLP-AE M2N2)", (0.285, -0.048)),
            ("3-4", "MLP-AE M2N2", "3-4 (MLP-AE M2N2)", (0.165, -0.095)),
            ("1-6", "USAD CANDI", "1-6 (USAD CANDI)", (0.205, -0.136)),
        ]
        for m, cfg, txt, xy_text in callouts:
            ax2.annotate(
                txt, xy=(float(data[cfg][1][m]), float(data[cfg][2][m])), xytext=xy_text,
                fontsize=8.6, color="#111111", ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color="#777777", lw=0.8, shrinkA=2, shrinkB=4),
                zorder=6,
            )

        ax2.set_title("(b) Hubungan Perubahan Rasio Anomali Lolos terhadap \u0394AUPRC", loc="left",
                      fontsize=10.4, fontweight="bold", pad=8)
        ax2.set_xlabel("\u0394Rasio Anomali Lolos (S4 R-DSPOT \u2212 S2 POT)", fontsize=9.8, labelpad=3)
        ax2.set_ylabel("\u0394AUPRC (S4 R-DSPOT \u2212 S2 POT)", fontsize=9.8, labelpad=3)
        ax2.tick_params(labelsize=9.4)

        row1 = [
            Line2D([], [], marker="o", linestyle="none", markersize=7.2, color=GRP_COLOR[g],
                   label=f"{g} (n = {counts[g]})") for g in GRP_ORDER
        ] + [
            Line2D([], [], marker="D", linestyle="-", linewidth=1.8, markersize=5.6,
                   color="#222222", label="Median & Q1\u2013Q3 (a)"),
        ]
        row2 = [
            Line2D([], [], marker=mk, linestyle="none", markersize=7.0, color="#444444", label=f"{lbl} (b)")
            for lbl, _, _, mk in configs
        ]
        leg1 = fig.legend(handles=row1, loc="lower center", bbox_to_anchor=(0.56, 0.044), ncol=4,
                          fontsize=8.6, columnspacing=1.0, handletextpad=0.35)
        fig.add_artist(leg1)
        fig.legend(handles=row2, loc="lower center", bbox_to_anchor=(0.56, 0.004), ncol=4,
                   fontsize=8.6, columnspacing=1.1, handletextpad=0.35)

        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        print("wrote", out_path)


def make_ablation_grad_clip(run_group_dir: pathlib.Path, out_path: pathlib.Path,
                            seed: int = 2023, machine: str = "2-8"):
    """2-panel MLP-AE CANDI DSPOT score timeline comparing gradient clipping 0.5 vs no clipping."""
    clip_dir = run_group_dir / f"seed{seed}" / "SMD" / machine / "mlp"
    noclip_dir = run_group_dir / "ablation_noclip" / f"seed{seed}" / "SMD" / machine / "mlp"
    z = np.load(clip_dir / "raw_scores_s1_MLP.npz")
    val_full = np.asarray(z["val"], dtype=float)
    base_test = np.load(clip_dir / "s1_q95" / "anomaly_score.npy").astype(float)
    label = np.load(clip_dir / "s1_q95" / "label.npy").astype(int)
    clip_test = np.load(clip_dir / "s4_candi_dspot" / "anomaly_score.npy").astype(float)
    noclip_raw = np.load(noclip_dir / "s4_candi_dspot" / "anomaly_score.npy").astype(float)
    noclip_test = np.where(np.isfinite(noclip_raw), noclip_raw, 0.0)

    n_test = len(base_test)
    val = val_full[-max(1, n_test // 10):]
    n_val = len(val)
    total_len = n_val + n_test
    x_test = np.arange(n_val, total_len)

    panels = [
        ("(a) Dengan gradient clipping 0,5", clip_test),
        ("(b) Tanpa gradient clipping", noclip_test),
    ]
    with plt.rc_context(BASE_RC):
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 8.2))
        fig.suptitle("Skor Anomali dengan TTA", fontsize=12.5, fontweight="bold", y=0.985)
        fig.text(0.5, 0.950, f"MLP-AE | Mesin {machine} | CANDI | DSPOT", ha="center", va="top",
                 fontsize=10.5, color="#333333")
        fig.subplots_adjust(left=0.115, right=0.985, top=0.90, bottom=0.075, hspace=0.45)

        top = max(float(np.quantile(np.concatenate([val, base_test, clip_test]), 0.999)), 1e5)
        handles = [
            Patch(facecolor="#FF0000", alpha=0.18, label="Segmen Anomali"),
            Line2D([], [], color="black", linestyle=":", linewidth=1.6, label="Akhir Validasi"),
            Line2D([], [], color="#1565C0", alpha=0.80, linewidth=1.4, label="Skor pengujian (tanpa adaptasi)"),
            Line2D([], [], color="#FF8F00", alpha=0.95, linewidth=1.4, label="Skor pengujian (dengan adaptasi)"),
        ]
        for ax, (title, adapt_arr) in zip(axes, panels):
            ax.grid(True, alpha=0.22, linestyle="--", zorder=0)
            for a, b in get_anomaly_segments(label):
                ax.axvspan(n_val + a, n_val + b, facecolor="#FF0000", alpha=0.18, linewidth=0, zorder=1)
            ax.plot(range(n_val), val, color="#1565C0", alpha=0.38, linewidth=0.8, zorder=2)
            ax.axvline(n_val, color="black", linestyle=":", linewidth=1.5, zorder=3)
            ax.plot(x_test, base_test, color="#1565C0", alpha=0.75, linewidth=0.95, zorder=2)
            ax.plot(x_test, adapt_arr, color="#FF8F00", alpha=0.92, linewidth=0.95, zorder=3)
            ax.set_xlim(0, total_len)
            ax.set_yscale("symlog", linthresh=1.0, linscale=0.9)
            ax.set_ylim(0.0, top * 1.4)
            ax.set_yticks([0, 1e0, 1e1, 1e2, 1e3, 1e4, 1e5])
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(id_thousands_fmt))
            ax.set_ylabel("Skor anomali (skala symlog)", fontsize=9.8)
            ax.set_xlabel("Time step", fontsize=9.8, labelpad=3)
            ax.set_title(title, loc="left", fontsize=10.5, pad=6)
            ax.tick_params(labelsize=9.2)
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17),
                      ncol=2, fontsize=9.2, columnspacing=1.5, handletextpad=0.5)

        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        print("wrote", out_path)


def make_rdspot_decomposition(run_smd_root: pathlib.Path, df: pd.DataFrame,
                              machines: list[str], out_path: pathlib.Path):
    """2-panel decomposition of R-DSPOT over DSPOT on S3: (a) 0-refit CUSUM vs >=1-refit bars; (b) per-machine scatter."""
    refit_dirs = parse_s3_refit_directions(run_smd_root, machines)
    model_specs = [
        ("pca", "PCA", "PCA", "o"),
        ("isolation_forest", "Isolation Forest", "IF", None),
        ("mlp", "MLP", "MLP-AE", "^"),
        ("usad", "USAD", "USAD", "s"),
    ]

    records = []
    for mkey, mname, short, mk in model_specs:
        s_r = df[(df["Model"] == mname) & (df["Scenario"] == "S3") & (df["Threshold"] == "R-DSPOT")].set_index("Machine")
        s_d = df[(df["Model"] == mname) & (df["Scenario"] == "S3") & (df["Threshold"] == "DSPOT")].set_index("Machine")
        for m in machines:
            dirs = refit_dirs[(m, mkey)]
            if not dirs:
                cat = "0 refit (CUSUM saja)"
            elif dirs == {"too_low"}:
                cat = "Refit naik"
            elif dirs == {"too_high"}:
                cat = "Refit turun"
            else:
                cat = "Refit 2 sisi"
            records.append({
                "Machine": m, "Model": mname, "Short": short, "Marker": mk,
                "HasRefit": len(dirs) > 0, "Category": cat,
                "dF1C": float(s_r.loc[m, "Composite F-score"] - s_d.loc[m, "Composite F-score"]),
                "dF1": float(s_r.loc[m, "F1-score"] - s_d.loc[m, "F1-score"]),
                "dFPR": float(s_r.loc[m, "FPR"] - s_d.loc[m, "FPR"]),
            })
    rdf = pd.DataFrame(records)

    bar_groups = [
        ("PCA", False, "PCA\n0 refit"),
        ("PCA", True, "PCA\n\u22651 refit"),
        ("IF", False, "IF\n0 refit"),
        ("MLP-AE", False, "MLP-AE\n0 refit"),
        ("MLP-AE", True, "MLP-AE\n\u22651 refit"),
        ("USAD", False, "USAD\n0 refit"),
        ("USAD", True, "USAD\n\u22651 refit"),
    ]
    cat_color = {
        "0 refit (CUSUM saja)": "#1E6FE0",
        "Refit naik": "#EE6C00",
        "Refit turun": "#1BAF7A",
        "Refit 2 sisi": "#8E24AA",
    }

    with plt.rc_context(BASE_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.95), gridspec_kw={"width_ratios": [1.05, 1.0]})
        fig.subplots_adjust(left=0.075, right=0.985, top=0.90, bottom=0.26, wspace=0.24)

        # Panel (a): grouped median bars
        x = np.arange(len(bar_groups))
        w = 0.37
        labels_x = []
        ax1.axhline(0.0, color="#999999", linestyle="--", linewidth=0.9, zorder=1)
        ax1.grid(True, axis="y", color="#E6E6E6", linewidth=0.75, zorder=0)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        for div in (1.5, 2.5, 4.5):
            ax1.axvline(div, color="#DCDCDC", linestyle=":", linewidth=0.9, zorder=1)

        for xi, (short, has_r, base_lbl) in enumerate(bar_groups):
            sub = rdf[(rdf["Short"] == short) & (rdf["HasRefit"] == has_r)]
            labels_x.append(f"{base_lbl}\n(n={len(sub)})")
            m_f1c, m_f1 = float(sub["dF1C"].median()), float(sub["dF1"].median())
            ax1.bar(xi - w / 2, m_f1c, width=w, color="#1E6FE0", zorder=3,
                    label="Median \u0394F1-C" if xi == 0 else None)
            ax1.bar(xi + w / 2, m_f1, width=w, color="#EE6C00", zorder=3,
                    label="Median \u0394F1-score" if xi == 0 else None)
            for idx_b, (bx, val) in enumerate(((xi - w / 2, m_f1c), (xi + w / 2, m_f1))):
                va = "bottom" if val >= 0 else "top"
                dy = 0.006 if val >= 0 else -0.007
                dx = -0.03 if idx_b == 0 else 0.03
                ax1.text(bx + dx, val + dy, fmt_id(val, 2), ha="center", va=va, fontsize=7.9, color="#111111")

        ax1.set_xticks(x)
        ax1.set_xticklabels(labels_x, fontsize=8.4)
        ax1.set_ylim(-0.08, 0.275)
        ax1.yaxis.set_major_formatter(id_dec_fmt(2))
        ax1.set_ylabel("Median Selisih (R-DSPOT \u2212 DSPOT)", fontsize=9.8)
        ax1.set_title("(a) Kontribusi 0 Refit (CUSUM) vs \u22651 Refit", loc="left", fontsize=10.5, fontweight="bold", pad=8)
        ax1.legend(loc="upper left", fontsize=9.0)

        # Panel (b): per-machine scatter (PCA, MLP-AE, USAD)
        ax2.axhline(0.0, color="#999999", linestyle="--", linewidth=0.9, zorder=1)
        ax2.axvline(0.0, color="#999999", linestyle="--", linewidth=0.9, zorder=1)
        ax2.grid(True, color="#E6E6E6", linewidth=0.75, zorder=0)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        sub_b = rdf[rdf["Short"] != "IF"]
        for _, r in sub_b.iterrows():
            ax2.scatter(r["dFPR"], r["dF1C"], s=58, marker=r["Marker"],
                        color=cat_color[r["Category"]], edgecolors="white", linewidths=0.65, alpha=0.92, zorder=3)

        callouts = [
            ("3-10", "PCA", "3-10 (PCA)", (-0.39, 0.695)),
            ("3-4", "MLP-AE", "3-4 (MLP-AE)", (-0.82, 0.655)),
            ("3-4", "USAD", "3-4 (PCA, USAD)", (-0.90, 0.365)),
            ("1-6", "USAD", "1-6 (USAD)", (-0.64, 0.455)),
            ("3-1", "MLP-AE", "3-1 (MLP-AE)", (-0.61, 0.545)),
            ("3-10", "MLP-AE", "3-10 (MLP-AE)", (-0.21, 0.635)),
            ("3-10", "USAD", "3-10 (USAD)", (-0.71, 0.325)),
            ("1-1", "MLP-AE", "1-1 (MLP-AE)", (-0.49, 0.415)),
            ("1-4", "USAD", "1-4 (PCA, USAD)", (-0.25, 0.340)),
            ("2-8", "USAD", "2-8 (3 model)", (-0.49, 0.105)),
        ]
        for m, sh, txt, xy_t in callouts:
            row = sub_b[(sub_b["Machine"] == m) & (sub_b["Short"] == sh)].iloc[0]
            ax2.annotate(txt, xy=(row["dFPR"], row["dF1C"]), xytext=xy_t, fontsize=8.3,
                         color="#111111", ha="left", va="center",
                         arrowprops=dict(arrowstyle="-", color="#666666", lw=0.8, shrinkA=2, shrinkB=4),
                         zorder=6)

        ax2.set_xlim(-0.92, 0.08)
        ax2.set_ylim(-0.08, 0.75)
        ax2.xaxis.set_major_formatter(id_dec_fmt(1))
        ax2.yaxis.set_major_formatter(id_dec_fmt(1))
        ax2.set_xlabel("\u0394FPR (R-DSPOT \u2212 DSPOT)", fontsize=9.8)
        ax2.set_ylabel("\u0394F1-C (R-DSPOT \u2212 DSPOT)", fontsize=9.8)
        ax2.set_title("(b) Sebaran Per Mesin (PCA, MLP-AE, USAD)", loc="left", fontsize=10.5, fontweight="bold", pad=8)

        leg_cat = [
            Line2D([], [], marker="o", linestyle="none", markersize=8.0, color=col, label=lbl)
            for lbl, col in cat_color.items()
        ]
        leg_mod = [
            Line2D([], [], marker=mk, linestyle="none", markersize=8.0, color="#3A3A3A", label=lbl)
            for lbl, mk in (("PCA", "o"), ("MLP-AE", "^"), ("USAD", "s"))
        ]
        l1 = fig.legend(handles=leg_cat, loc="lower center", bbox_to_anchor=(0.52, 0.068), ncol=4,
                        fontsize=9.2, columnspacing=1.5, handletextpad=0.4)
        fig.add_artist(l1)
        fig.legend(handles=leg_mod, loc="lower center", bbox_to_anchor=(0.52, 0.010), ncol=3,
                   fontsize=9.2, columnspacing=1.8, handletextpad=0.4)

        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        print("wrote", out_path)


def make_shift_group_medians(df: pd.DataFrame, shift_groups: dict[str, str], out_path: pathlib.Path):
    """3-panel heatmap of median dF1-C, dF1-score, and dFPR across shift groups for all 24 confirmatory pairs."""
    machines = sorted(shift_groups.keys())
    counts = {g: sum(1 for v in shift_groups.values() if v == g) for g in GRP_ORDER}
    comps = (
        [(f"S2\u2212S1 | {'MLP-AE' if m=='MLP' else m} {a} ({th})", m, ("S2", a, th), ("S1", "None", th))
         for m in ("MLP", "USAD") for a in ("M2N2", "CANDI") for th in ("q95", "POT")]
        + [(f"S3\u2212S1 | {'IF' if m=='Isolation Forest' else ('MLP-AE' if m=='MLP' else m)} ({th})", m,
            ("S3", "None", th), ("S1", "None", "POT"))
           for m in ("PCA", "Isolation Forest", "MLP", "USAD") for th in ("DSPOT", "R-DSPOT")]
        + [(f"S4\u2212S2 | {'MLP-AE' if m=='MLP' else m} {a} ({th})", m, ("S4", a, th), ("S2", a, "POT"))
           for m in ("MLP", "USAD") for a in ("M2N2", "CANDI") for th in ("DSPOT", "R-DSPOT")]
    )

    def series_of(model, spec, metric):
        sc, tta, th = spec
        sub = df[(df["Model"] == model) & (df["Scenario"] == sc) &
                 (df["TTA"] == tta) & (df["Threshold"] == th)].set_index("Machine")
        return sub[metric].reindex(machines)

    metrics_cfg = [
        ("Composite F-score", "\u0394F1-C", "RdBu", (-0.15, 0.15), [-0.1, 0.0, 0.1]),
        ("F1-score", "\u0394F1-score", "RdBu", (-0.15, 0.15), [-0.1, 0.0, 0.1]),
        ("FPR", "\u0394FPR", "RdBu_r", (-0.12, 0.12), [-0.1, -0.05, 0.0, 0.05, 0.1]),
    ]

    with plt.rc_context(BASE_RC):
        fig, axes = plt.subplots(1, 3, figsize=(8.8, 7.8), sharey=True)
        fig.suptitle("Median Selisih Performa Menurut Kelompok Shift", fontsize=12.0, fontweight="bold", y=0.975)
        fig.subplots_adjust(left=0.225, right=0.985, top=0.90, bottom=0.145, wspace=0.06)

        col_labels = [f"{g}\n(n={counts[g]})" for g in GRP_ORDER]
        for ax, (metric, title, cmap_name, (vmin, vmax), cticks) in zip(axes, metrics_cfg):
            mat = np.zeros((len(comps), len(GRP_ORDER)), dtype=float)
            for ri, (_, model, c_spec, b_spec) in enumerate(comps):
                d = series_of(model, c_spec, metric) - series_of(model, b_spec, metric)
                for ci, grp in enumerate(GRP_ORDER):
                    ms = [m for m in machines if shift_groups[m] == grp]
                    mat[ri, ci] = float(d.loc[ms].median())

            im = ax.imshow(mat, aspect="auto", cmap=cmap_name, vmin=vmin, vmax=vmax)
            for div in (7.5, 15.5):
                ax.axhline(div, color="#111111", linewidth=1.25)

            for ri in range(len(comps)):
                for ci in range(len(GRP_ORDER)):
                    v = mat[ri, ci]
                    norm_v = abs(v) / max(abs(vmin), abs(vmax))
                    txt_col = "white" if norm_v > 0.62 else "#111111"
                    ax.text(ci, ri, fmt_id(v, 3, signed=True), ha="center", va="center",
                            fontsize=8.0, color=txt_col)

            ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
            ax.set_xticks(range(len(GRP_ORDER)))
            ax.set_xticklabels(col_labels, fontsize=8.4)
            ax.tick_params(axis="x", length=4)

            pos = ax.get_position()
            cax = fig.add_axes([pos.x0 + 0.01, 0.055, pos.width - 0.02, 0.013])
            cb = fig.colorbar(im, cax=cax, orientation="horizontal")
            cb.set_ticks(cticks)
            cb.set_ticklabels([fmt_id(t, 2).rstrip("0").rstrip(",") if t != 0 else "0" for t in cticks])
            cb.ax.tick_params(labelsize=8.2)

        axes[0].set_yticks(range(len(comps)))
        axes[0].set_yticklabels([c[0] for c in comps], fontsize=8.5)
        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        print("wrote", out_path)


def draw_threshold_panel(ax, run_root: pathlib.Path, machine: str, mkey: str, show_xlabel: bool = True):
    folder = run_root / machine / mkey
    z = np.load(next(folder.glob("raw_scores_s1_*.npz")))
    val_full = np.asarray(z["val"], dtype=float)
    test = np.load(folder / "s1_q95" / "anomaly_score.npy").astype(float)
    label = np.load(folder / "s1_q95" / "label.npy").astype(int)
    n_test = len(test)
    val = val_full[-max(1, n_test // 10):]
    n_val = len(val)
    total_len = n_val + n_test

    mcsv = pd.read_csv(folder / "metrics.csv")
    s1 = mcsv[mcsv["Scenario"] == "S1"].set_index("Threshold")["Threshold value"]

    thresholds, scores = {}, {}
    for name, csv_key in [("q95", "q95"), ("POT", "POT"), ("Oracle F1-C", "Best F1")]:
        thresholds[name] = float(s1[csv_key])
        mrow = mcsv[(mcsv["Scenario"] == "S1") & (mcsv["Threshold"] == csv_key)].iloc[0]
        scores[name] = (float(mrow["F1-score"]), float(mrow["Composite F-score"]))

    of1_th, of1_f1, of1_f1c, _, _ = compute_oracle_f1(test, label)
    thresholds["Oracle F1"] = of1_th
    scores["Oracle F1"] = (of1_f1, of1_f1c)

    for name, sub in [("DSPOT", "s3_dspot"), ("R-DSPOT", "s3_rdspot")]:
        thresholds[name] = np.load(folder / sub / "threshold_trace.npy")
        mrow = mcsv[(mcsv["Scenario"] == "S3") & (mcsv["Threshold"] == name)].iloc[0]
        scores[name] = (float(mrow["F1-score"]), float(mrow["Composite F-score"]))

    every = np.concatenate([val, test])
    top = float(np.quantile(every, 0.997))
    ax.grid(True, alpha=0.22, linestyle="--", zorder=0)

    markings = []
    for i, (a, b) in enumerate(get_anomaly_segments(label)):
        span = ax.axvspan(n_val + a, n_val + b, facecolor="#FF0000", alpha=0.18, linewidth=0,
                          label="Segmen Anomali", zorder=1)
        if i == 0:
            markings.append(span)
    ax.plot(range(n_val), val, color="#1565C0", alpha=0.38, linewidth=0.8, zorder=2)
    ax.plot(range(n_val, total_len), test, color="#1565C0", alpha=0.78, linewidth=0.95, zorder=2)
    anomalous = np.flatnonzero(label == 1)
    if len(anomalous):
        markings.append(ax.scatter(n_val + anomalous, test[anomalous], color="#D32F2F", s=7,
                                   label="Titik Anomali", zorder=3))
    markings.append(ax.axvline(n_val, color="black", linestyle=":", linewidth=1.45,
                               label="Akhir Validasi", zorder=3))

    style_key = {"q95": "q95", "POT": "POT", "Oracle F1-C": "Best F1",
                 "Oracle F1": "Oracle F1", "DSPOT": "DSPOT", "R-DSPOT": "R-DSPOT"}
    lines = {}
    for name in ("q95", "POT", "Oracle F1-C", "Oracle F1", "DSPOT", "R-DSPOT"):
        sk = style_key[name]
        col = THRESHOLD_STYLE[sk]
        ls = THRESHOLD_LINESTYLE.get(sk, "-")
        lw = 1.9 if sk in THRESHOLD_LINESTYLE else 1.65
        f1v, f1cv = scores[name]
        lbl = f"{name} ({fmt_id(f1v, 3)} / {fmt_id(f1cv, 3)})"
        v = thresholds[name]
        if np.ndim(v) == 0:
            lines[name] = ax.axhline(float(v), color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=4)
            if float(v) <= 3 * top:
                top = max(top, float(v))
        else:
            lines[name] = ax.step(np.arange(n_val, total_len), v, where="post", color=col,
                                  linestyle=ls, linewidth=lw, label=lbl, zorder=4)[0]
            top = max(top, float(np.quantile(v, 0.997)))

    ax.set_xlim(0, total_len)
    apply_symlog(ax, val, float(every.min()), top * 1.15)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(id_thousands_fmt))
    ax.set_ylabel("Skor anomali (skala symlog)", fontsize=9.8)
    if show_xlabel:
        ax.set_xlabel("Time step", fontsize=9.8, labelpad=3)
    ax.tick_params(labelsize=9.4)

    handles = (
        markings
        + [lines["q95"], lines["POT"], lines["Oracle F1-C"]]
        + [lines["Oracle F1"], lines["DSPOT"], lines["R-DSPOT"]]
    )
    return handles, scores


def draw_adaptation_panel(ax, run_root: pathlib.Path, machine: str, mkey: str,
                          sub_dir: str, th_label: str, show_xlabel: bool = False):
    folder = run_root / machine / mkey
    z = np.load(next(folder.glob("raw_scores_s1_*.npz")))
    val_full = np.asarray(z["val"], dtype=float)
    base_test = np.load(folder / "s1_q95" / "anomaly_score.npy").astype(float)
    label = np.load(folder / "s1_q95" / "label.npy").astype(int)
    adapt_test = np.load(folder / sub_dir / "anomaly_score.npy").astype(float)
    mcsv = pd.read_csv(folder / "metrics.csv")
    sc_code = "S2" if sub_dir.startswith("s2_") else "S4"
    mrow = mcsv[(mcsv["Scenario"] == sc_code) & (mcsv["TTA"] == "M2N2") & (mcsv["Threshold"] == th_label)].iloc[0]
    f1v, f1cv = float(mrow["F1-score"]), float(mrow["Composite F-score"])

    n_test = len(base_test)
    val = val_full[-max(1, n_test // 10):]
    n_val = len(val)
    total_len = n_val + n_test

    ax.grid(True, alpha=0.22, linestyle="--", zorder=0)
    for a, b in get_anomaly_segments(label):
        ax.axvspan(n_val + a, n_val + b, facecolor="#FF0000", alpha=0.18, linewidth=0, zorder=1)
    ax.plot(range(n_val), val, color="#1565C0", alpha=0.38, linewidth=0.8, zorder=2)
    ax.axvline(n_val, color="black", linestyle=":", linewidth=1.45, zorder=3)

    x = np.arange(n_val, total_len)
    ax.plot(x, base_test, color="#1565C0", alpha=0.72, linewidth=0.95, zorder=2)
    ax.plot(x, adapt_test, color="#FF8F00", alpha=0.90, linewidth=0.95, zorder=3)

    every = np.concatenate([val, base_test, adapt_test])
    top = float(np.quantile(every, 0.997))

    trace_path = folder / sub_dir / "threshold_trace.npy"
    if trace_path.exists():
        tr = np.load(trace_path)
        ax.step(x, tr, where="post", color="#111111", linewidth=1.6, alpha=0.92, zorder=4)
        top = max(top, float(np.quantile(tr, 0.997)))
    else:
        th_val = float(mrow["Threshold value"])
        ax.axhline(th_val, color="#111111", linewidth=1.65, alpha=0.92, zorder=4)
        if th_val <= 3 * top:
            top = max(top, th_val)

    ax.set_xlim(0, total_len)
    apply_symlog(ax, val, float(every.min()), top * 1.15)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(id_thousands_fmt))
    ax.set_ylabel("Skor anomali (skala symlog)", fontsize=9.8)
    if show_xlabel:
        ax.set_xlabel("Time step", fontsize=9.8, labelpad=3)
    ax.tick_params(labelsize=9.4)
    return f1v, f1cv


def make_threshold_single(run_root: pathlib.Path, machine: str, model: str, out_path: pathlib.Path):
    fig = build_threshold_comparison(run_root / machine / model, machine, model)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote", out_path)


def make_case_study(run_root: pathlib.Path, machine: str, out_path: pathlib.Path):
    """3-panel case study timeline (S1/S3 + S2 M2N2 POT + S4 M2N2 R-DSPOT) for one machine on MLP-AE."""
    with plt.rc_context(BASE_RC):
        fig, axes = plt.subplots(3, 1, figsize=(7.2, 8.15), sharex=True)

        handles_a, _ = draw_threshold_panel(axes[0], run_root, machine, "mlp", show_xlabel=False)
        axes[0].set_title("(a) Perbandingan Threshold pada Model Statis (S1 dan S3)", loc="left",
                          fontsize=10.2, fontweight="bold", pad=4)

        f1_s2, f1c_s2 = draw_adaptation_panel(axes[1], run_root, machine, "mlp", "s2_m2n2_pot", "POT", show_xlabel=False)
        axes[1].set_title(
            f"(b) Adaptasi TTA pada Static Threshold: S2 M2N2, POT (F1 {fmt_id(f1_s2, 3)} / F1-C {fmt_id(f1c_s2, 3)})",
            loc="left", fontsize=10.2, fontweight="bold", pad=4,
        )

        f1_s4, f1c_s4 = draw_adaptation_panel(axes[2], run_root, machine, "mlp", "s4_m2n2_rdspot", "R-DSPOT", show_xlabel=True)
        axes[2].set_title(
            f"(c) Adaptasi TTA pada Dynamic Threshold: S4 M2N2, R-DSPOT (F1 {fmt_id(f1_s4, 3)} / F1-C {fmt_id(f1c_s4, 3)})",
            loc="left", fontsize=10.2, fontweight="bold", pad=4,
        )

        x0, width = 0.11, 0.875
        axes[0].set_position([x0, 0.720, width, 0.245])
        axes[1].set_position([x0, 0.375, width, 0.220])
        axes[2].set_position([x0, 0.118, width, 0.220])

        axes[0].legend(handles=handles_a, loc="upper center", bbox_to_anchor=(0.48, -0.055),
                       ncol=3, fontsize=8.8, columnspacing=0.95, handletextpad=0.4,
                       handlelength=2.1, markerscale=1.25)

        handles_bc = [
            Patch(facecolor="#FF0000", alpha=0.18, label="Segmen Anomali"),
            Line2D([], [], color="black", linestyle=":", linewidth=1.6, label="Akhir Validasi"),
            Line2D([], [], color="#111111", linewidth=1.8, label="Threshold seleksi (POT / R-DSPOT)"),
            Line2D([], [], color="#1565C0", alpha=0.82, linewidth=1.6, label="Skor pengujian (tanpa adaptasi)"),
            Line2D([], [], color="#FF8F00", alpha=0.95, linewidth=1.6, label="Skor pengujian (dengan adaptasi)"),
        ]
        fig.legend(handles=handles_bc, loc="lower center", bbox_to_anchor=(0.53, 0.004),
                   ncol=3, fontsize=8.9, columnspacing=1.1, handletextpad=0.4, handlelength=2.0)

        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        print("wrote", out_path)


def make_operational_fp_burden(run_root: pathlib.Path, df: pd.DataFrame, machines: list[str],
                               oracle_f1_means: dict, out_path: pathlib.Path):
    """2-panel lollipop plot comparing mean FPR and mean FP hours/day across models and thresholds."""
    models = [("pca", "PCA", "PCA"), ("isolation_forest", "Isolation Forest", "Isolation\nForest"),
              ("mlp", "MLP", "MLP-AE"), ("usad", "USAD", "USAD")]
    configs = [
        ("q95", "S1", "None", "q95", "#1E88E5", "o"),
        ("POT", "S1", "None", "POT", "#F46D3B", "o"),
        ("DSPOT", "S3", "None", "DSPOT", "#F5A600", "o"),
        ("R-DSPOT", "S3", "None", "R-DSPOT", "#D81B60", "o"),
        ("Oracle F1", "OR1", "None", "Oracle F1", "#7B1FA2", "D"),
        ("Oracle F1-C", "S1", "None", "Best F1", "#00897B", "s"),
    ]
    sub_map = {
        ("S1", "None", "q95"): "s1_q95", ("S1", "None", "POT"): "s1_pot",
        ("S1", "None", "Best F1"): "s1_best_f1", ("S3", "None", "DSPOT"): "s3_dspot",
        ("S3", "None", "R-DSPOT"): "s3_rdspot",
    }

    def get_fp_hours_mean(mkey, mname, sc, tta, th):
        if sc == "OR1":
            return oracle_f1_means[mname]["FPH"]
        sdir = sub_map[(sc, tta, th)]
        vals = []
        for m in machines:
            f = run_root / m / mkey / sdir
            pred = np.load(f / "prediction.npy")
            lbl = np.load(run_root / m / mkey / "s1_q95" / "label.npy")
            vals.append(fp_hours_per_day(pred, lbl))
        return float(np.mean(vals))

    y_pos = np.arange(len(models))
    offsets = np.linspace(-0.33, 0.33, len(configs))

    with plt.rc_context(BASE_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 5.05), sharey=True)
        fig.subplots_adjust(left=0.145, right=0.985, top=0.91, bottom=0.19, wspace=0.10)

        for ax in (ax1, ax2):
            for ri in range(len(models)):
                if ri % 2 == 1:
                    ax.axhspan(ri - 0.46, ri + 0.46, color="#F7F7F7", zorder=0)
                if ri > 0:
                    ax.axhline(ri - 0.49, color="#E0E0E0", linewidth=0.7, zorder=1)
            ax.grid(True, axis="x", color="#E6E6E6", linewidth=0.75, zorder=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        for ci, (cname, sc, tta, th, col, mk) in enumerate(configs):
            fprs, fphs = [], []
            for mkey, mname, _ in models:
                if sc == "OR1":
                    fprs.append(oracle_f1_means[mname]["FPR"])
                else:
                    g = df[(df["Model"] == mname) & (df["Scenario"] == sc) &
                           (df["TTA"] == tta) & (df["Threshold"] == th)]
                    fprs.append(float(g["FPR"].mean()))
                fphs.append(get_fp_hours_mean(mkey, mname, sc, tta, th))

            ys = y_pos + offsets[ci]
            for yv, xv1, xv2 in zip(ys, fprs, fphs):
                ax1.plot([0.0, xv1], [yv, yv], color=col, linewidth=1.7, alpha=0.55, zorder=2)
                ax2.plot([0.0, xv2], [yv, yv], color=col, linewidth=1.7, alpha=0.55, zorder=2)
            ax1.scatter(fprs, ys, s=40, marker=mk, color=col, edgecolors="white", linewidths=0.5, zorder=4)
            ax2.scatter(fphs, ys, s=40, marker=mk, color=col, edgecolors="white", linewidths=0.5, zorder=4)

            is_bold = cname == "R-DSPOT"
            for yv, xv1, xv2 in zip(ys, fprs, fphs):
                ax1.text(xv1 + 0.009, yv, fmt_id(xv1, 3), va="center", ha="left",
                         fontsize=7.3, fontweight=("bold" if is_bold else "normal"),
                         color=("#111111" if is_bold else "#3A3A3A"))
                ax2.text(xv2 + 0.36, yv, fmt_id(xv2, 1), va="center", ha="left",
                         fontsize=7.6, fontweight=("bold" if is_bold else "normal"),
                         color=("#111111" if is_bold else "#3A3A3A"))

        ax1.set_xlim(0.0, 0.395)
        ax1.set_xticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35])
        ax1.set_xticklabels(["0", "0,05", "0,10", "0,15", "0,20", "0,25", "0,30", "0,35"], fontsize=9.0)
        ax1.set_xlabel("Rata-rata FPR", fontsize=9.8, labelpad=4)
        ax1.set_title("(a) Rata-rata FPR", loc="left", fontsize=10.4, fontweight="bold", pad=7)

        ax2.set_xlim(0.0, 15.2)
        ax2.set_xticks([0, 3, 6, 9, 12, 15])
        ax2.set_xticklabels(["0", "3", "6", "9", "12", "15"], fontsize=9.4)
        ax2.set_xlabel("Rata-rata Jam dengan FP / Hari", fontsize=9.8, labelpad=4)
        ax2.set_title("(b) Rata-rata Jam dengan FP per Hari", loc="left", fontsize=10.4, fontweight="bold", pad=7)

        ax1.set_yticks(y_pos)
        ax1.set_yticklabels([m[2] for m in models], fontsize=9.8, fontweight="bold")
        ax1.invert_yaxis()
        ax1.set_ylim(len(models) - 0.5, -0.5)

        handles = [
            Line2D([], [], marker=mk, linestyle="-", linewidth=1.8, markersize=7.2, color=col, label=cname)
            for cname, _, _, _, col, mk in configs
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, 0.005), ncol=3,
                   fontsize=9.5, columnspacing=1.5, handletextpad=0.45)

        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        print("wrote", out_path)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-group", default="thesis")
    p.add_argument("--seed", type=int, default=2023)
    p.add_argument("--out", default=None, help="default: runs/<run-group>/figures")
    p.add_argument("--only", default=None, help="comma-separated figure keys to generate (default: all)")
    args = p.parse_args()

    group_dir = RUNS_DIR / args.run_group
    run_root = group_dir / f"seed{args.seed}" / "SMD"
    out_dir = pathlib.Path(args.out) if args.out else group_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(",")) if args.only else None
    want = lambda key: only is None or key in only

    shift_groups = load_shift_groups(group_dir)
    machines = sorted(shift_groups.keys())

    df = pd.concat([pd.read_csv(f) for f in sorted(run_root.glob("*/*/metrics.csv"))], ignore_index=True)
    df["Machine"] = df["Machine"].astype(str)
    df["TTA"] = df["TTA"].fillna("None").astype(str)

    def get_series(model, scenario, tta, threshold, metric):
        sub = df[(df["Model"] == model) & (df["Scenario"] == scenario) &
                 (df["TTA"] == tta) & (df["Threshold"] == threshold)].set_index("Machine")
        return sub[metric].reindex(machines)

    oracle_f1_means = None
    if want("f1c_vs_fpr") or want("operational_fp_burden"):
        oracle_f1_means = {}
        for mkey, mname in [("pca", "PCA"), ("isolation_forest", "Isolation Forest"), ("mlp", "MLP"), ("usad", "USAD")]:
            vals = []
            for m in machines:
                f = run_root / m / mkey
                _, f1v, f1cv, fprv, fphv = compute_oracle_f1(
                    np.load(f / "s1_q95" / "anomaly_score.npy"),
                    np.load(f / "s1_q95" / "label.npy"),
                )
                vals.append((f1v, f1cv, fprv, fphv))
            arr = np.array(vals)
            oracle_f1_means[mname] = {
                "F1": arr[:, 0].mean(), "F1-C": arr[:, 1].mean(),
                "FPR": arr[:, 2].mean(), "FPH": arr[:, 3].mean(),
            }

    if want("feature_shift_grid"):
        fig = build_feature_shift_figure(["1-1", "1-3", "2-7", "2-8"], layout="2x2")
        dest = out_dir / "feature_shift_grid.png"
        fig.savefig(dest, dpi=300, bbox_inches="tight", pad_inches=0.06)
        plt.close(fig)
        print("wrote", dest)

    if want("daily_score_shift"):
        fig = build_daily_score_shift(run_root, model_key="mlp")
        dest = out_dir / "daily_score_shift.png"
        fig.savefig(dest, dpi=300, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        print("wrote", dest)

    if want("seed_sensitivity"):
        make_seed_sensitivity(group_dir, out_dir / "seed_sensitivity.png", main_seed=args.seed)

    if want("f1c_vs_fpr"):
        make_f1c_vs_fpr(df, oracle_f1_means, out_dir / "f1c_vs_fpr.png")

    c_s2 = [
        ("MLP-AE M2N2 (q95)", "MLP", "M2N2", "q95"), ("MLP-AE M2N2 (POT)", "MLP", "M2N2", "POT"),
        ("MLP-AE CANDI (q95)", "MLP", "CANDI", "q95"), ("MLP-AE CANDI (POT)", "MLP", "CANDI", "POT"),
        ("USAD M2N2 (q95)", "USAD", "M2N2", "q95"), ("USAD M2N2 (POT)", "USAD", "M2N2", "POT"),
        ("USAD CANDI (q95)", "USAD", "CANDI", "q95"), ("USAD CANDI (POT)", "USAD", "CANDI", "POT"),
    ]
    if want("delta_s2_vs_s1"):
        make_paired_dist_figure(
            [
                {"title": "(a) Selisih F1-C (S2 \u2212 S1)", "xlabel": "\u0394F1-C",
                 "rows": [(l, get_series(m, "S2", t, th, "Composite F-score") - get_series(m, "S1", "None", th, "Composite F-score")) for l, m, t, th in c_s2],
                 "xlim": (-0.12, 0.54), "xticks": [-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5], "nd": 3, "tick_nd": 1},
                {"title": "(b) Selisih AUPRC (S2 \u2212 S1)", "xlabel": "\u0394AUPRC",
                 "rows": [(l, get_series(m, "S2", t, th, "AUPRC") - get_series(m, "S1", "None", th, "AUPRC")) for l, m, t, th in c_s2],
                 "xlim": (-0.12, 0.54), "xticks": [-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5], "nd": 3, "tick_nd": 1},
            ],
            shift_groups, out_dir / "delta_s2_vs_s1.png", group_dividers=[3.5],
        )

    c_s3 = [
        ("PCA (DSPOT)", "PCA", "DSPOT"), ("PCA (R-DSPOT)", "PCA", "R-DSPOT"),
        ("IF (DSPOT)", "Isolation Forest", "DSPOT"), ("IF (R-DSPOT)", "Isolation Forest", "R-DSPOT"),
        ("MLP-AE (DSPOT)", "MLP", "DSPOT"), ("MLP-AE (R-DSPOT)", "MLP", "R-DSPOT"),
        ("USAD (DSPOT)", "USAD", "DSPOT"), ("USAD (R-DSPOT)", "USAD", "R-DSPOT"),
    ]
    if want("delta_s3_vs_s1"):
        make_paired_dist_figure(
            [
                {"title": "(a) Selisih F1-C (S3 \u2212 S1 POT)", "xlabel": "\u0394F1-C",
                 "rows": [(l, get_series(m, "S3", "None", th, "Composite F-score") - get_series(m, "S1", "None", "POT", "Composite F-score")) for l, m, th in c_s3],
                 "xlim": (-0.54, 0.90), "xticks": [-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8], "nd": 3, "tick_nd": 1},
                {"title": "(b) Selisih F1-score (S3 \u2212 S1 POT)", "xlabel": "\u0394F1-score",
                 "rows": [(l, get_series(m, "S3", "None", th, "F1-score") - get_series(m, "S1", "None", "POT", "F1-score")) for l, m, th in c_s3],
                 "xlim": (-0.54, 0.90), "xticks": [-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8], "nd": 3, "tick_nd": 1},
            ],
            shift_groups, out_dir / "delta_s3_vs_s1.png", group_dividers=[1.5, 3.5, 5.5],
        )

    if want("threshold_comparison_1-1_isolation_forest"):
        make_threshold_single(run_root, "1-1", "isolation_forest",
                              out_dir / "threshold_comparison_1-1_isolation_forest.png")

    c_s4 = [
        ("MLP-AE M2N2 (DSPOT)", "MLP", "M2N2", "DSPOT"), ("MLP-AE M2N2 (R-DSPOT)", "MLP", "M2N2", "R-DSPOT"),
        ("MLP-AE CANDI (DSPOT)", "MLP", "CANDI", "DSPOT"), ("MLP-AE CANDI (R-DSPOT)", "MLP", "CANDI", "R-DSPOT"),
        ("USAD M2N2 (DSPOT)", "USAD", "M2N2", "DSPOT"), ("USAD M2N2 (R-DSPOT)", "USAD", "M2N2", "R-DSPOT"),
        ("USAD CANDI (DSPOT)", "USAD", "CANDI", "DSPOT"), ("USAD CANDI (R-DSPOT)", "USAD", "CANDI", "R-DSPOT"),
    ]
    if want("delta_s4_vs_s2"):
        make_paired_dist_figure(
            [
                {"title": "(a) Selisih F1-C (S4 \u2212 S2 POT)", "xlabel": "\u0394F1-C",
                 "rows": [(l, get_series(m, "S4", t, th, "Composite F-score") - get_series(m, "S2", t, "POT", "Composite F-score")) for l, m, t, th in c_s4],
                 "xlim": (-0.36, 0.80), "xticks": [-0.2, 0.0, 0.2, 0.4, 0.6], "nd": 3, "tick_nd": 1},
                {"title": "(b) Selisih F1-score (S4 \u2212 S2 POT)", "xlabel": "\u0394F1-score",
                 "rows": [(l, get_series(m, "S4", t, th, "F1-score") - get_series(m, "S2", t, "POT", "F1-score")) for l, m, t, th in c_s4],
                 "xlim": (-0.36, 0.80), "xticks": [-0.2, 0.0, 0.2, 0.4, 0.6], "nd": 3, "tick_nd": 1},
            ],
            shift_groups, out_dir / "delta_s4_vs_s2.png", group_dividers=[3.5],
        )

    if want("s4_selection_vs_auprc"):
        make_s4_selection_vs_auprc(run_root, shift_groups, out_dir / "s4_selection_vs_auprc.png")

    if want("delta_s4_vs_s3_and_gate"):
        rows_s4s3, rows_delta = [], []
        for l, m, t, th in c_s4:
            s4 = get_series(m, "S4", t, th, "Composite F-score")
            s3 = get_series(m, "S3", "None", th, "Composite F-score")
            s2p = get_series(m, "S2", t, "POT", "Composite F-score")
            s1p = get_series(m, "S1", "None", "POT", "Composite F-score")
            rows_s4s3.append((l, s4 - s3))
            rows_delta.append((l, (s4 - s2p) - (s3 - s1p)))
        make_paired_dist_figure(
            [
                {"title": "(a) Selisih F1-C (S4 \u2212 S3)", "xlabel": "\u0394F1-C",
                 "rows": rows_s4s3, "xlim": (-0.42, 0.46), "xticks": [-0.4, -0.2, 0.0, 0.2, 0.4], "nd": 3, "tick_nd": 1},
                {"title": "(b) Interaksi Peran Seleksi \u03b4\u2098 pada F1-C",
                 "xlabel": "\u03b4\u2098 = (S4 \u2212 S2-POT) \u2212 (S3 \u2212 S1-POT)",
                 "rows": rows_delta, "xlim": (-0.42, 0.46), "xticks": [-0.4, -0.2, 0.0, 0.2, 0.4], "nd": 3, "tick_nd": 1},
            ],
            shift_groups, out_dir / "delta_s4_vs_s3_and_gate.png", group_dividers=[3.5],
        )

    if want("ablation_grad_clip_2-8"):
        make_ablation_grad_clip(group_dir, out_dir / "ablation_grad_clip_2-8.png", seed=args.seed, machine="2-8")

    if want("rdspot_decomposition"):
        make_rdspot_decomposition(run_root, df, machines, out_dir / "rdspot_decomposition.png")

    if want("threshold_comparison_3-10_pca"):
        make_threshold_single(run_root, "3-10", "pca", out_dir / "threshold_comparison_3-10_pca.png")

    if want("shift_group_medians"):
        make_shift_group_medians(df, shift_groups, out_dir / "shift_group_medians.png")

    for m in REP_MACHINES:
        if want(f"case_study_{m}") or want("case_studies"):
            make_case_study(run_root, m, out_dir / f"case_study_{m}.png")

    if want("operational_fp_burden"):
        make_operational_fp_burden(run_root, df, machines, oracle_f1_means, out_dir / "operational_fp_burden.png")

    print("done ->", out_dir)


if __name__ == "__main__":
    main()
