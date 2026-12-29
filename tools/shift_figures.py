"""Shift analysis figures on SMD: input shift from raw features, score shift from a run's saved S1 scores.

Input shift: every validation and test day against the fit days (`tsad/analysis/shift.py::screen_periods`).
Score shift: a detector's S1 score on normal test windows against its validation scores (`score_shift`).
Nothing is refit; scores are read from `raw_scores_s1_<model>.npz`.

Writes under `runs/<--out>/` (default `runs/thesis/shift/`):
  index.csv              one row per machine: input novel days, each model's class, and figure filename
  scores.csv             score shift summary per machine and model
  fig_00_overview.png    overview across all machines (unless `--daily-only`)
  fig_<NN>_<machine>.png per-machine 3-panel shift diagnostic (unless `--daily-only`)

With `--daily-out <path.png>` (or `--daily-only`), writes the compact daily score-shift comparison panel
with static q95 and POT threshold lines overlaid for representative shift-group machines.

Run: python tools/shift_figures.py --run thesis/seed2023 --model mlp
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from tsad.analysis.shift import DAY, input_shift, score_shift, screen_periods, shift_class, verdict  # noqa: E402
from tsad.analysis.shift_plots import INK, PAPER, SHIFT_C, TEST_C, VAL_C, plot_machine, plot_overview  # noqa: E402
from tsad.config import RUNS_DIR  # noqa: E402
from tsad.configs import load_preset  # noqa: E402
from tsad.data import load_smd_machine  # noqa: E402
from tsad.reporting.figures import THRESHOLD_STYLE  # noqa: E402

MACHINES = [f"1-{i}" for i in range(1, 9)] + [f"2-{i}" for i in range(1, 10)] + [f"3-{i}" for i in range(1, 12)]
MODELS = {"mlp": "MLP", "usad": "USAD", "pca": "PCA"}
SHORT = {"Isolation Forest": "IF"}

DEFAULT_DAILY_PANELS = [
    ("1-3", r"(a) Mesin 1-3 ($\it{Validation\ shift}$)"),
    ("2-8", r"(b) Mesin 2-8 ($\it{Score\ shift}$ parsial)"),
    ("3-4", r"(c) Mesin 3-4 ($\it{Score\ shift}$ ekstrem)"),
]


def _fmt_thr(val: float) -> str:
    if val >= 100:
        return f"{val:.0f}"
    if val >= 10:
        return f"{val:.1f}".replace(".", ",")
    return f"{val:.2f}".replace(".", ",")


def build_daily_score_shift(run_smd_root: pathlib.Path, model_key: str = "mlp",
                            panels: list[tuple[str, str]] | None = None,
                            val_fraction: float | None = None) -> plt.Figure:
    """Multi-panel daily S1 score distributions (validation vs test) with static q95 and POT thresholds."""
    if val_fraction is None:
        val_fraction = load_preset("thesis").preprocess.val_fraction
    panels = panels or DEFAULT_DAILY_PANELS
    model_name = MODELS[model_key]
    model_label = "MLP-AE" if model_key == "mlp" else model_name

    rc = {
        **PAPER,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Calibri", "DejaVu Sans"],
        "font.size": 10.5, "axes.labelsize": 10.5, "axes.titlesize": 11.5,
        "xtick.labelsize": 9.8, "ytick.labelsize": 9.8, "legend.frameon": False,
    }
    with plt.rc_context(rc):
        fig, axes = plt.subplots(len(panels), 1, figsize=(6.15, 6.85), squeeze=False)
        fig.subplots_adjust(left=0.135, right=0.975, top=0.955, bottom=0.175, hspace=0.43)

        for ax, (machine, title) in zip(axes.flat, panels):
            z = np.load(run_smd_root / machine / model_key / f"raw_scores_s1_{model_name}.npz")
            sc = score_shift(z["val"], z["test"], z["label"])
            n_val = len(sc["val_percentiles"])
            n_test = len(sc["test_percentiles"])
            # Derive fit day count cleanly from raw train length if available, else val_fraction
            try:
                d = load_smd_machine(machine)
                n_fit = int(len(d["train"]) * (1 - val_fraction)) // DAY
            except Exception:
                n_fit = int(round(n_val * (1 - val_fraction) / val_fraction))

            mcsv = pd.read_csv(run_smd_root / machine / model_key / "metrics.csv")
            s1 = mcsv[mcsv["Scenario"] == "S1"].set_index("Threshold")["Threshold value"]
            thr_q95, thr_pot = float(s1["q95"]), float(s1["POT"])

            x_val = np.arange(n_fit + 1, n_fit + n_val + 1)
            x_test = np.arange(n_fit + n_val + 1, n_fit + n_val + n_test + 1)
            lo, hi = sc["band"]

            ax.axhspan(lo, hi, color=VAL_C, alpha=0.15, linewidth=0, zorder=1)
            ax.axhline(thr_q95, color=THRESHOLD_STYLE["q95"], linestyle=":", linewidth=1.35, zorder=3)
            ax.axhline(thr_pot, color=THRESHOLD_STYLE["POT"], linestyle="--", linewidth=1.65, zorder=4)

            q_val, q_test = sc["val_percentiles"], sc["test_percentiles"][:n_test]
            hit = sc["shifted"][:n_test]
            test_c = np.where(hit, SHIFT_C, TEST_C)
            for x, q, c in ((x_val, q_val, VAL_C), (x_test, q_test, test_c)):
                ax.vlines(x, q[:, 0], q[:, 4], color=c, linewidth=0.95, zorder=2)
                ax.vlines(x, q[:, 1], q[:, 3], color=c, linewidth=3.4, zorder=2)
            ax.plot(x_val, q_val[:, 2], "o", ms=5.0, color=VAL_C,
                    markeredgecolor="#ffffff", markeredgewidth=0.65, zorder=5)
            ax.plot(x_test[~hit], q_test[~hit, 2], "o", ms=5.0, color=TEST_C,
                    markeredgecolor="#ffffff", markeredgewidth=0.65, zorder=5)
            ax.plot(x_test[hit], q_test[hit, 2], "D", ms=5.8, color=SHIFT_C,
                    markeredgecolor=INK, markeredgewidth=0.55, zorder=6)
            ax.plot(x_test, sc["anomaly_max"][:n_test], "_", ms=9.5, mew=1.8, color=INK, zorder=7)

            ax.set_yscale("log")
            if machine in ("1-3", "2-8"):
                ax.set_yticks([1e-2, 1e0, 1e2, 1e4, 1e6])
            elif machine == "3-4":
                ax.set_yticks([1e-1, 1e0, 1e1, 1e2, 1e3])
            ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext())
            ax.yaxis.set_minor_formatter(mticker.NullFormatter())
            ax.yaxis.set_minor_locator(mticker.NullLocator())

            ymin, ymax = ax.get_ylim()
            ax.set_ylim(ymin * 0.55, max(ymax, thr_pot * 3.0) * 1.55)

            div_x = n_fit + n_val + 0.5
            ax.axvline(div_x, color=INK, linewidth=0.95, zorder=4)
            ax.set_xlim(n_fit + 0.4, n_fit + n_val + n_test + 0.6)
            all_days = np.arange(n_fit + 1, n_fit + n_val + n_test + 1)
            ax.set_xticks(all_days)
            ax.set_xticklabels([str(int(day)) for day in all_days])
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.set_ylabel(f"Skor anomali {model_label}", fontsize=10.0)
            ax.set_title(title, loc="left", fontsize=10.8, pad=16)

            ax.text(n_fit + 0.5 + n_val / 2, 1.02, "Val", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=9.8)
            ax.text(div_x + n_test / 2, 1.02, "Uji", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=9.8)

            # Inline threshold value callouts placed away from score bars
            mid_x = div_x + n_test * 0.40
            if machine == "1-3":
                px, qx, p_mult, q_mult, q_va = div_x + 5.5, div_x + 5.5, 1.6, 1.4, "bottom"
            elif machine == "2-8":
                px, qx, p_mult, q_mult, q_va = div_x + 6.0, n_fit + n_val + n_test - 1.2, 2.0, 0.55, "top"
            else:
                px, qx, p_mult, q_mult, q_va = mid_x + 2.5, mid_x + 2.5, 1.45, 0.72, "top"
            ax.text(px, thr_pot * p_mult, f"POT = {_fmt_thr(thr_pot)}",
                    color=THRESHOLD_STYLE["POT"], fontsize=8.8, fontweight="bold",
                    ha="center", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.85))
            ax.text(qx, thr_q95 * q_mult, f"q95 = {_fmt_thr(thr_q95)}",
                    color=THRESHOLD_STYLE["q95"], fontsize=8.5,
                    ha="center", va=q_va,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82))

        axes.flat[-1].set_xlabel("Hari", fontsize=10.5, labelpad=4)

        handles_main = [
            Patch(facecolor=VAL_C, alpha=0.18, label="validasi 5\u201395%"),
            Line2D([], [], marker="o", linestyle="none", ms=5.2, color=VAL_C,
                   markeredgecolor="white", markeredgewidth=0.6, label="hari validasi"),
            Line2D([], [], marker="o", linestyle="none", ms=5.2, color=TEST_C,
                   markeredgecolor="white", markeredgewidth=0.6, label="hari pengujian, dalam rentang"),
            Line2D([], [], marker="D", linestyle="none", ms=5.6, color=SHIFT_C,
                   markeredgecolor=INK, markeredgewidth=0.5, label="hari pengujian, luar rentang"),
            Line2D([], [], marker="_", linestyle="none", ms=9.5, mew=1.8, color=INK, label="puncak anomali"),
        ]
        handles_thr = [
            Line2D([], [], linestyle=":", linewidth=1.5, color=THRESHOLD_STYLE["q95"], label="threshold q95"),
            Line2D([], [], linestyle="--", linewidth=1.7, color=THRESHOLD_STYLE["POT"], label="threshold POT"),
        ]
        leg1 = fig.legend(handles=handles_main, loc="lower center", bbox_to_anchor=(0.54, 0.042),
                          ncol=3, fontsize=8.9, columnspacing=1.1, handletextpad=0.45)
        fig.add_artist(leg1)
        fig.legend(handles=handles_thr, loc="lower center", bbox_to_anchor=(0.54, 0.004),
                   ncol=2, fontsize=9.0, columnspacing=2.2, handletextpad=0.5, handlelength=2.4)
        return fig


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default="thesis/seed2023", help="run folder under runs/ holding SMD/<machine>/<model>/")
    p.add_argument("--model", default="mlp", choices=sorted(MODELS), help="reference model for the score panel")
    p.add_argument("--machine", default=",".join(MACHINES))
    p.add_argument("--out", default="thesis/shift", help="output folder under runs/")
    p.add_argument("--daily-out", default=None, help="optional path to write the daily score-shift comparison PNG")
    p.add_argument("--daily-only", action="store_true", help="only build the daily score-shift comparison PNG")
    args = p.parse_args()
    val_fraction = load_preset("thesis").preprocess.val_fraction
    run = RUNS_DIR / args.run / "SMD"

    if args.daily_out or args.daily_only:
        dest = pathlib.Path(args.daily_out) if args.daily_out else RUNS_DIR / args.out / "daily_score_shift.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig = build_daily_score_shift(run, model_key=args.model, val_fraction=val_fraction)
        fig.savefig(dest, dpi=300, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        print("wrote", dest)
        if args.daily_only:
            return

    out = RUNS_DIR / args.out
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
            row[SHORT.get(name, name)] = f"{s['novel']}/{s['days']}" if s else "\u2013"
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
