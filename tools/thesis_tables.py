"""Generate all summary, statistical test, ablation, cost, seed-check, and per-machine CSV tables
from a saved run into `runs/<run-group>/tables/`.

Reads `runs/<run-group>/seed<N>/SMD/<machine>/<model>/metrics.csv` (filtering non-main seeds to
`--check-machines`), plus `runs/<run-group>/shift/index.csv` and `runs/<run-group>/ablation_noclip/`
when present. Optional array-derived metrics (`Oracle F1`, `FP hours/day`, pre-refit threshold)
are computed automatically when `.npy` artifacts are available locally and skipped gracefully otherwise.

Run: python tools/thesis_tables.py --run-group thesis --main-seed 2023
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from experiments.run_folder import read_metrics  # noqa: E402
from tsad.config import DATA_DIR, RUNS_DIR  # noqa: E402
from tsad.evaluation.metrics import point_adjustment  # noqa: E402
from tsad.reporting import compare as cmp  # noqa: E402

CHECK_MACHINES = ["1-1", "1-3", "2-7", "2-8", "3-4"]
DEFAULT_SEEDS = [2023, 2024, 2025]
TESTED_METRICS = {
    "RQ 1": ["F1-score", "Composite F-score", "AUPRC"],
    "RQ 3": ["F1-score", "Composite F-score"],
    "RQ 4": ["F1-score", "Composite F-score", "AUPRC"],
}
SUPPORT_METRICS = {
    "RQ 1": ["Precision", "Recall", "Recall PA", "FPR"],
    "RQ 3": ["Precision", "Recall", "Recall PA", "FPR", "Event recall", "Detection delay (min)"],
    "RQ 4": ["Precision", "Recall", "Recall PA", "FPR", "Event recall", "Detection delay (min)"],
}
MODEL_DIR_TO_NAME = {"pca": "PCA", "isolation_forest": "Isolation Forest", "mlp": "MLP", "usad": "USAD"}
MODEL_NAME_TO_DIR = {v: k for k, v in MODEL_DIR_TO_NAME.items()}
REFIT_LOG_PAT = re.compile(r"\[R-DSPOT\]\s+step\s+(\d+):\s+(too_low|too_high)\s*->\s*threshold\s+([0-9.eE+-]+)")


def load_runs(group_dir: pathlib.Path, seeds: list[int], main_seed: int,
              check_machines: list[str]) -> pd.DataFrame:
    """Load metrics.csv across the requested seeds, restricting non-main seeds to `check_machines`."""
    frames = []
    for seed in seeds:
        sdir = group_dir / f"seed{seed}" / "SMD"
        if not sdir.exists():
            continue
        for f in sorted(sdir.glob("*/*/metrics.csv")):
            machine = f.parent.parent.name
            if seed != main_seed and machine not in check_machines:
                continue
            frames.append(read_metrics(f))
    if not frames:
        raise SystemExit(f"no metrics.csv under {group_dir} for seeds {seeds}")
    df = pd.concat(frames, ignore_index=True)
    df["Seed"] = df["Seed"].astype(int)
    df["Machine"] = df["Machine"].astype(str)
    df["TTA"] = df["TTA"].fillna("None").astype(str)
    print(f"loaded {len(frames)} metrics.csv ({len(df)} rows), seeds {sorted(int(s) for s in df['Seed'].unique())}")
    return df


def fp_hours_per_day(pred: np.ndarray, label: np.ndarray) -> float:
    label, pred = np.asarray(label), np.asarray(pred)
    fp = (pred.astype(int) == 1) & (label.astype(int) == 0)
    n_hours = len(fp) // 60
    if n_hours == 0:
        return 0.0
    return float(fp[:n_hours * 60].reshape(n_hours, 60).any(axis=1).sum() / (len(fp) / 1440.0))


def oracle_f1_metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    keep = labels != -1
    y, s = labels[keep].astype(int), scores[keep].astype(float)
    pr, rc, th = precision_recall_curve(y, s)
    pr, rc = pr[:-1], rc[:-1]
    f1 = 2 * pr * rc / (pr + rc + 1e-12)
    best_th = float(th[int(np.argmax(f1))])
    pred = (scores >= best_th).astype(int)
    p = pred[keep]
    hmean = lambda a, b: 2 * a * b / (a + b) if (a + b) > 0 else 0.0
    prec = float(p[y == 1].sum() / p.sum()) if p.sum() else 0.0
    rec = float(p[y == 1].mean()) if (y == 1).any() else 0.0
    rec_pa = float(point_adjustment(y, p)[y == 1].mean()) if (y == 1).any() else 0.0
    return {
        "Threshold value": best_th,
        "Precision": prec,
        "Recall": rec,
        "F1-score": hmean(prec, rec),
        "Recall PA": rec_pa,
        "Composite F-score": hmean(prec, rec_pa),
        "FPR": float(p[y == 0].mean()),
        "FP hours/day": fp_hours_per_day(pred, labels),
    }


def _cell_artifact_dir(scenario: str, tta: str, threshold: str) -> str:
    th_slug = threshold.lower().replace(" ", "_").replace("-", "")
    if tta == "None":
        return f"{scenario.lower()}_{th_slug}"
    return f"{scenario.lower()}_{tta.lower()}_{th_slug}"


def compute_array_metrics(run_smd_root: pathlib.Path, df_main: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-machine Oracle F1 metrics and per-cell FP hours/day when `.npy` files exist locally."""
    machines = sorted(df_main["Machine"].unique())
    oracle_rows, fph_rows = [], []

    for m in machines:
        for mkey, mname in MODEL_DIR_TO_NAME.items():
            mdir = run_smd_root / m / mkey
            s1_score = mdir / "s1_q95" / "anomaly_score.npy"
            s1_label = mdir / "s1_q95" / "label.npy"
            if not (s1_score.exists() and s1_label.exists()):
                continue
            scores = np.load(s1_score)
            labels = np.load(s1_label)
            om = oracle_f1_metrics(scores, labels)
            s1_auprc = float(df_main[(df_main["Machine"] == m) & (df_main["Model"] == mname) &
                                     (df_main["Scenario"] == "S1") & (df_main["Threshold"] == "q95")]["AUPRC"].iloc[0])
            oracle_rows.append({"Machine": m, "Model": mname, "Scenario": "S1", "TTA": "None",
                                "Threshold": "Oracle F1", "AUPRC": s1_auprc, **om})
            fph_rows.append({"Machine": m, "Model": mname, "Scenario": "S1", "TTA": "None",
                             "Threshold": "Oracle F1", "FP hours/day": om["FP hours/day"]})

            sub_df = df_main[(df_main["Machine"] == m) & (df_main["Model"] == mname)]
            for _, r in sub_df.iterrows():
                art_dir = mdir / _cell_artifact_dir(r["Scenario"], r["TTA"], r["Threshold"])
                pred_f = art_dir / "prediction.npy"
                if pred_f.exists():
                    fph_rows.append({
                        "Machine": m, "Model": mname, "Scenario": r["Scenario"],
                        "TTA": r["TTA"], "Threshold": r["Threshold"],
                        "FP hours/day": fp_hours_per_day(np.load(pred_f), labels),
                    })
    return pd.DataFrame(oracle_rows), pd.DataFrame(fph_rows)


def build_overall_means(df_main: pd.DataFrame, oracle_df: pd.DataFrame) -> pd.DataFrame:
    """28-machine mean F1-score, F1-C, AUPRC, and FPR for every configuration (S1-S4 + Oracle F1)."""
    rows = []
    for mname in cmp.ALL_MODELS:
        cells = [(mname, c) for m, c in cmp.every_cell() if m == mname]
        # Add S1 Oracle F1-C ("Best F1") right after S1 POT
        ordered = []
        for _, c in cells:
            ordered.append(c)
            if c.scenario == "S1" and c.threshold == "POT":
                ordered.append(cmp.Cell("S1", "None", "Best F1"))
        for c in ordered:
            sub = df_main[(df_main["Model"] == mname) & (df_main["Scenario"] == c.scenario) &
                          (df_main["TTA"] == c.tta) & (df_main["Threshold"] == c.threshold)]
            if sub.empty:
                continue
            disp_th = "Oracle F1-C" if c.threshold == "Best F1" else c.threshold
            rows.append({
                "Model": mname, "Scenario": c.scenario, "TTA": c.tta, "Threshold": disp_th,
                "F1-score": float(sub["F1-score"].mean()),
                "Composite F-score": float(sub["Composite F-score"].mean()),
                "AUPRC": float(sub["AUPRC"].mean()),
                "FPR": float(sub["FPR"].mean()),
                "Machines": int(len(sub)),
            })
            if c.threshold == "Best F1" and not oracle_df.empty:
                osub = oracle_df[oracle_df["Model"] == mname]
                if not osub.empty:
                    rows.append({
                        "Model": mname, "Scenario": "S1", "TTA": "None", "Threshold": "Oracle F1",
                        "F1-score": float(osub["F1-score"].mean()),
                        "Composite F-score": float(osub["Composite F-score"].mean()),
                        "AUPRC": float(osub["AUPRC"].mean()),
                        "FPR": float(osub["FPR"].mean()),
                        "Machines": int(len(osub)),
                    })
    return pd.DataFrame(rows)


def build_cost_max(df_main: pd.DataFrame) -> pd.DataFrame:
    """Maximum per-machine computation times grouped by model, scenario, and TTA method."""
    dfc = df_main.copy()
    dfc["Threshold update (ms/timestep)"] = dfc["Threshold update time (us/timestep)"] / 1000.0
    dfc["Total (ms/timestep)"] = (
        dfc["Inference time (ms/timestep)"].fillna(0.0)
        + dfc["TTA time (ms/timestep)"].fillna(0.0)
        + dfc["Threshold update (ms/timestep)"].fillna(0.0)
    )
    row_defs = [
        ("PCA", "S1 / S3 (DSPOT, R-DSPOT)", (dfc["Model"] == "PCA") & dfc["Scenario"].isin(["S1", "S3"]) & (dfc["Threshold"] != "Best F1")),
        ("Isolation Forest", "S1 / S3 (DSPOT, R-DSPOT)", (dfc["Model"] == "Isolation Forest") & dfc["Scenario"].isin(["S1", "S3"]) & (dfc["Threshold"] != "Best F1")),
        ("MLP", "S1 / S3 (DSPOT, R-DSPOT)", (dfc["Model"] == "MLP") & dfc["Scenario"].isin(["S1", "S3"]) & (dfc["Threshold"] != "Best F1")),
        ("MLP", "S2 / S4 M2N2", (dfc["Model"] == "MLP") & (dfc["TTA"] == "M2N2")),
        ("MLP", "S2 / S4 CANDI", (dfc["Model"] == "MLP") & (dfc["TTA"] == "CANDI")),
        ("USAD", "S1 / S3 (DSPOT, R-DSPOT)", (dfc["Model"] == "USAD") & dfc["Scenario"].isin(["S1", "S3"]) & (dfc["Threshold"] != "Best F1")),
        ("USAD", "S2 / S4 M2N2", (dfc["Model"] == "USAD") & (dfc["TTA"] == "M2N2")),
        ("USAD", "S2 / S4 CANDI", (dfc["Model"] == "USAD") & (dfc["TTA"] == "CANDI")),
    ]
    rows = []
    for model, label, mask in row_defs:
        s = dfc[mask]
        if s.empty:
            continue
        is_tta = "S1" not in label
        dsp = s[s["Threshold"] == "DSPOT"]["Threshold update (ms/timestep)"]
        rds = s[s["Threshold"] == "R-DSPOT"]["Threshold update (ms/timestep)"]
        tot_idx = s["Total (ms/timestep)"].idxmax()
        rows.append({
            "Model": model, "Group": label,
            "Train max (s)": float(s["Train time (s)"].max()),
            "Inference max (ms/step)": float(s["Inference time (ms/timestep)"].max()),
            "TTA max (ms/step)": float(s["TTA time (ms/timestep)"].max()) if is_tta else np.nan,
            "DSPOT max (ms/step)": float(dsp.max()) if len(dsp) else np.nan,
            "R-DSPOT max (ms/step)": float(rds.max()) if len(rds) else np.nan,
            "Total max (ms/step)": float(s.loc[tot_idx, "Total (ms/timestep)"]),
            "Total max machine": str(s.loc[tot_idx, "Machine"]),
            "Total max cell": f"{s.loc[tot_idx, 'Scenario']} {s.loc[tot_idx, 'Threshold']}",
        })
    return pd.DataFrame(rows)


def build_rdspot_refit_log(run_smd_root: pathlib.Path, machines: list[str]) -> pd.DataFrame:
    """Extract every applied S3 R-DSPOT refit event from `run_log_none.txt` (with pre-refit threshold when trace exists)."""
    rows = []
    for m in machines:
        for mkey in ("pca", "isolation_forest", "mlp", "usad"):
            mdir = run_smd_root / m / mkey
            lf = mdir / "run_log_none.txt"
            if not lf.exists():
                continue
            trace_f = mdir / "s3_rdspot" / "threshold_trace.npy"
            trace = np.load(trace_f) if trace_f.exists() else None
            for line in lf.read_text(encoding="utf-8", errors="replace").splitlines():
                mm = REFIT_LOG_PAT.search(line)
                if not mm:
                    continue
                step = int(mm.group(1))
                direction = mm.group(2)
                thr_after = float(mm.group(3))
                thr_before = float(trace[step - 1]) if (trace is not None and 0 < step <= len(trace)) else np.nan
                rows.append({
                    "Machine": m, "Model": MODEL_DIR_TO_NAME[mkey],
                    "Day": step // 1440 + 1, "Step": step,
                    "Trigger": direction,
                    "Direction": "Naik" if direction == "too_low" else "Turun",
                    "Threshold before": thr_before, "Threshold after": thr_after,
                })
    return pd.DataFrame(rows)


def build_ablation_grad_clip(group_dir: pathlib.Path, df_main: pd.DataFrame, seed: int = 2023) -> pd.DataFrame:
    """Compare MLP-AE CANDI DSPOT on machine 2-8 with gradient clipping 0.5 vs without gradient clipping."""
    nc_dir = group_dir / "ablation_noclip" / f"seed{seed}" / "SMD" / "2-8" / "mlp"
    nc_csv = nc_dir / "metrics.csv"
    if not nc_csv.exists():
        return pd.DataFrame()
    clip_row = df_main[(df_main["Machine"] == "2-8") & (df_main["Model"] == "MLP") &
                       (df_main["Scenario"] == "S4") & (df_main["TTA"] == "CANDI") &
                       (df_main["Threshold"] == "DSPOT")].iloc[0]
    df_nc = pd.read_csv(nc_csv)
    nc_row = df_nc[df_nc["Scenario"] == "S4-GATE+DYN_DSPOT+CANDI"].iloc[0]
    nc_prec, nc_rpa = float(nc_row["Precision"]), float(nc_row["Recall_PA"])
    nc_f1c = 2 * nc_prec * nc_rpa / (nc_prec + nc_rpa) if (nc_prec + nc_rpa) > 0 else 0.0

    nc_log_f = nc_dir / "run_log_candi.txt"
    non_finite_count: float | int = np.nan
    if nc_log_f.exists():
        mm = re.search(r"(\d+)\s+non-finite scores were capped", nc_log_f.read_text(encoding="utf-8", errors="replace"))
        if mm:
            non_finite_count = int(mm.group(1))
    if pd.isna(non_finite_count):
        nc_score_f = nc_dir / "s4_candi_dspot" / "anomaly_score.npy"
        if nc_score_f.exists():
            non_finite_count = int((~np.isfinite(np.load(nc_score_f))).sum())

    metrics = [
        ("F1-score", float(clip_row["F1-score"]), float(nc_row["F1"])),
        ("Composite F-score", float(clip_row["Composite F-score"]), nc_f1c),
        ("Precision", float(clip_row["Precision"]), nc_prec),
        ("Recall", float(clip_row["Recall"]), float(nc_row["Recall"])),
        ("Recall PA", float(clip_row["Recall PA"]), nc_rpa),
        ("FPR", float(clip_row["FPR"]), float(nc_row["Test_Normal_FPR"])),
        ("AUPRC", float(clip_row["AUPRC"]), float(nc_row["AUPRC"])),
        ("Anomaly contamination", float(clip_row["Anomaly contamination"]), float(nc_row["Anomalies_Trained_On"])),
        ("Update ratio", float(clip_row["Update ratio"]), float(nc_row["Update_Ratio"])),
        ("Non-finite test scores", 0, non_finite_count),
    ]
    return pd.DataFrame(metrics, columns=["Metric", "Grad clip 0.5", "No grad clip"])


def enrich_adaptation_ratios(df_main: pd.DataFrame, run_smd_root: pathlib.Path) -> pd.DataFrame:
    """Ensure `Stream anomaly share`, `Update anomaly share`, and `Normal update ratio` are populated."""
    out = df_main.copy()
    if {"Stream anomaly share", "Update anomaly share", "Normal update ratio"}.issubset(out.columns) and \
            out.loc[out["Scenario"].isin(["S2", "S4"]), "Normal update ratio"].notna().all():
        return out
    machines = sorted(out["Machine"].unique())
    p_w, p_t = {}, {}
    for m in machines:
        lbl_w = run_smd_root / m / "mlp" / "s1_q95" / "label.npy"
        if lbl_w.exists():
            p_w[m] = float((np.load(lbl_w) == 1).mean())
        else:
            s1_r = out[(out["Machine"] == m) & (out["Model"] == "MLP") & (out["Scenario"] == "S1") & (out["Threshold"] == "q95")].iloc[0]
            tot = float(s1_r["TP"] + s1_r["FP"] + s1_r["FN"] + s1_r["TN"])
            p_w[m] = float(s1_r["TP"] + s1_r["FN"]) / tot if tot > 0 else np.nan
        tlbl_f = DATA_DIR / "SMD" / "test_label" / f"machine-{m}.txt"
        if tlbl_f.exists():
            tlbl = np.loadtxt(tlbl_f, delimiter=",")
            p_t[m] = float((np.lib.stride_tricks.sliding_window_view(tlbl, 10) == 1).mean())
        else:
            p_t[m] = p_w[m]

    for col in ("Stream anomaly share", "Update anomaly share", "Normal update ratio"):
        if col not in out.columns:
            out[col] = np.nan
    mask = out["Scenario"].isin(["S2", "S4"])
    for idx, r in out[mask].iterrows():
        pa = p_t[r["Machine"]] if r["TTA"] == "M2N2" else p_w[r["Machine"]]
        u = float(r["Update ratio"])
        ral = float(r["Anomaly contamination"])
        out.at[idx, "Stream anomaly share"] = pa
        out.at[idx, "Update anomaly share"] = (pa * ral / u) if u > 0 else np.nan
        out.at[idx, "Normal update ratio"] = ((u - pa * ral) / (1.0 - pa)) if pa < 1.0 else np.nan
    return out


def build_seed_summary(df: pd.DataFrame, machines: list[str]) -> pd.DataFrame:
    """Mean and sample SD of F1-score and F1-C across seeds per machine, model (non-PCA), and cell."""
    sub = df[df["Machine"].isin(machines) & (df["Model"] != "PCA") & (df["Threshold"] != "Best F1")]
    rows = []
    for (m, model, sc, tta, th), g in sub.groupby(["Machine", "Model", "Scenario", "TTA", "Threshold"], sort=True):
        rows.append({
            "Machine": m, "Model": model, "Scenario": sc, "TTA": tta, "Threshold": th,
            "Seeds": int(len(g)),
            "F1 mean": float(g["F1-score"].mean()),
            "F1 SD": float(g["F1-score"].std(ddof=1)) if len(g) > 1 else 0.0,
            "F1-C mean": float(g["Composite F-score"].mean()),
            "F1-C SD": float(g["Composite F-score"].std(ddof=1)) if len(g) > 1 else 0.0,
        })
    return pd.DataFrame(rows)


def build_per_machine_pivots(df_main: pd.DataFrame, oracle_df: pd.DataFrame,
                             fph_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per-machine wide tables for F1-score, F1-C, FPR, FP hours/day, static AUPRC, and TTA adaptation ratios."""
    out = {}
    comb = df_main.copy()
    if not oracle_df.empty:
        comb = pd.concat([comb, oracle_df], ignore_index=True)
    comb["Config"] = comb.apply(
        lambda r: f"{r['Model']} | {r['Scenario']}" + ("" if r["TTA"] == "None" else f" {r['TTA']}")
                  + f" | {'Oracle F1-C' if r['Threshold'] == 'Best F1' else r['Threshold']}",
        axis=1,
    )
    for tag, col in (("per_machine_f1.csv", "F1-score"),
                     ("per_machine_f1c.csv", "Composite F-score"),
                     ("per_machine_fpr.csv", "FPR")):
        out[tag] = comb.pivot_table(index="Machine", columns="Config", values=col, aggfunc="first").reset_index()

    if not fph_df.empty:
        f2 = fph_df.copy()
        f2["Config"] = f2.apply(
            lambda r: f"{r['Model']} | {r['Scenario']}" + ("" if r["TTA"] == "None" else f" {r['TTA']}")
                      + f" | {'Oracle F1-C' if r['Threshold'] == 'Best F1' else r['Threshold']}",
            axis=1,
        )
        out["per_machine_fp_hours.csv"] = f2.pivot_table(
            index="Machine", columns="Config", values="FP hours/day", aggfunc="first"
        ).reset_index()

    s1_q = df_main[(df_main["Scenario"] == "S1") & (df_main["Threshold"] == "q95")]
    auprc_piv = s1_q.pivot_table(index="Machine", columns="Model", values="AUPRC", aggfunc="first").reset_index()
    # Add anomaly window share from S1 MLP TP+FN / total
    mlp_s1 = s1_q[s1_q["Model"] == "MLP"].set_index("Machine")
    auprc_piv["Anomaly window share"] = auprc_piv["Machine"].map(
        lambda m: float(mlp_s1.loc[m, "TP"] + mlp_s1.loc[m, "FN"]) /
                  float(mlp_s1.loc[m, "TP"] + mlp_s1.loc[m, "FP"] + mlp_s1.loc[m, "FN"] + mlp_s1.loc[m, "TN"])
    )
    out["per_machine_auprc_static.csv"] = auprc_piv

    for mname, tag in (("MLP", "per_machine_adaptation_mlp.csv"), ("USAD", "per_machine_adaptation_usad.csv")):
        sub = df_main[(df_main["Model"] == mname) & df_main["Scenario"].isin(["S2", "S4"])].copy()
        sub["Cell"] = sub["TTA"] + " " + sub["Threshold"]
        ral = sub.pivot_table(index="Machine", columns="Cell", values="Anomaly contamination", aggfunc="first")
        rnl = sub.pivot_table(index="Machine", columns="Cell", values="Normal update ratio", aggfunc="first")
        ral.columns = [f"Anomaly pass | {c}" for c in ral.columns]
        rnl.columns = [f"Normal pass | {c}" for c in rnl.columns]
        out[tag] = pd.concat([ral, rnl], axis=1).reset_index()
    return out


def build_shift_group_medians(df_main: pd.DataFrame, shift_index: pd.DataFrame,
                              comparisons: list[cmp.Comparison]) -> pd.DataFrame:
    """Median dF1-C, dF1-score, and dFPR split across the 3 shift groups (Score shift / Validation shift / Normal)."""
    groups = {}
    for _, r in shift_index.iterrows():
        score_sh = any(str(r.get(c, "")).lower() == "true" for c in ("PCA shifted", "MLP shifted", "USAD shifted"))
        if score_sh:
            groups[str(r["machine"])] = "Score shift"
        else:
            vn, vd = map(int, str(r["Validasi"]).split("/"))
            groups[str(r["machine"])] = "Validation shift" if (vd > 0 and vn >= vd / 2) else "Normal"
    rows = []
    for metric in ("Composite F-score", "F1-score", "FPR"):
        for c in comparisons:
            d = cmp.deltas(df_main, c, metric)
            # Keep raw (cell - base) sign convention for FPR column clarity via explicit signed difference
            if metric == "FPR":
                d = -d
            gmap = d.index.get_level_values("Machine").map(groups)
            row = {**c.describe(), "Metric": metric}
            for grp in ("Score shift", "Validation shift", "Normal"):
                vals = d[np.asarray(gmap == grp)]
                row[grp] = float(vals.median()) if len(vals) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-group", default="thesis")
    p.add_argument("--main-seed", type=int, default=2023)
    p.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    p.add_argument("--check-machines", default=",".join(CHECK_MACHINES))
    p.add_argument("--shift-index", default=None, help="default: runs/<run-group>/shift/index.csv")
    p.add_argument("--out", default=None, help="default: runs/<run-group>/tables")
    args = p.parse_args()

    group_dir = RUNS_DIR / args.run_group
    seeds = [int(s) for s in args.seeds.split(",")]
    machines = args.check_machines.split(",")
    df = load_runs(group_dir, seeds, args.main_seed, machines)
    out = pathlib.Path(args.out) if args.out else group_dir / "tables"
    out.mkdir(parents=True, exist_ok=True)
    write = lambda table, name: (table.to_csv(out / name, index=False), print("wrote", out / name))

    run_smd_root = group_dir / f"seed{args.main_seed}" / "SMD"
    df_main = enrich_adaptation_ratios(df[df["Seed"] == args.main_seed].copy(), run_smd_root)
    all_machines = sorted(df_main["Machine"].unique())

    oracle_df, fph_df = compute_array_metrics(run_smd_root, df_main)
    if oracle_df.empty:
        print("note: .npy arrays not found locally; Oracle F1 and FP hours/day tables skipped")

    comparisons = cmp.confirmatory()
    by_group = {g: [c for c in comparisons if c.group == g] for g in ("RQ 1", "RQ 3", "RQ 4")}

    write(df, "all_metrics.csv")
    write(build_overall_means(df_main, oracle_df), "overall_means.csv")
    write(cmp.cells_table(df_main, [cmp.PRIMARY], cmp.s1_cells(), seed=args.main_seed), "s1_baseline.csv")

    for group, part in by_group.items():
        tag = group.replace(" ", "").lower()
        tested = pd.concat([cmp.comparison_table(df_main, part, metric=m, test=True, seed=args.main_seed)
                            for m in TESTED_METRICS[group]], ignore_index=True)
        write(tested, f"{tag}.csv")
        support = pd.concat([cmp.comparison_table(df_main, part, metric=m, test=False, seed=args.main_seed)
                             for m in SUPPORT_METRICS[group]], ignore_index=True)
        write(support, f"{tag}_support.csv")

    s4_s3 = pd.concat([cmp.comparison_table(df_main, cmp.s4_against_s3(), metric=m, test=True, seed=args.main_seed)
                       for m in ("F1-score", "Composite F-score", "AUPRC")], ignore_index=True)
    write(s4_s3, "s4_vs_s3.csv")
    write(pd.concat([cmp.gate_table(df_main, metric=m, seed=args.main_seed)
                     for m in ("F1-score", "Composite F-score")], ignore_index=True), "gate.csv")

    write(cmp.cells_table(df_main, cmp.ADAPTATION_RATIOS, cmp.adaptation_cells(), seed=args.main_seed), "adaptation.csv")
    write(pd.concat([cmp.rdspot_table(df_main, metric=m, seed=args.main_seed)
                     for m in ("F1-score", "Composite F-score", "FPR")], ignore_index=True), "rdspot_vs_dspot.csv")

    refit_log = build_rdspot_refit_log(run_smd_root, all_machines)
    if not refit_log.empty:
        write(refit_log, "rdspot_refits.csv")

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        write(cmp.cells_table(df_main, cmp.COST_COLUMNS, cmp.every_cell(), seed=args.main_seed), "cost_median.csv")
    write(build_cost_max(df_main), "cost_max.csv")

    if not fph_df.empty:
        fph_summary = (
            fph_df.groupby(["Model", "Scenario", "TTA", "Threshold"], as_index=False)["FP hours/day"]
            .agg(Mean="mean", Max="max", Median="median", Machines="count")
        )
        write(fph_summary, "fp_hours.csv")

    ablation_df = build_ablation_grad_clip(group_dir, df_main, seed=args.main_seed)
    if not ablation_df.empty:
        write(ablation_df, "ablation_grad_clip.csv")

    if len(df["Seed"].unique()) > 1:
        seed_comps = [c for c in comparisons if c.model != "PCA"]
        write(cmp.seed_table(df, seed_comps, machines, args.main_seed), "seed_deltas.csv")
        write(cmp.seed_range_table(df, machines), "seed_s1_range.csv")
        write(build_seed_summary(df, machines), "seed_summary.csv")

    write(cmp.machine_table(df_main, comparisons, machines, args.main_seed), "shift_machines.csv")
    write(cmp.machine_details(df_main, machines, args.main_seed), "shift_machine_details.csv")

    for tag, tbl in build_per_machine_pivots(df_main, oracle_df, fph_df).items():
        write(tbl, tag)

    shift_idx_path = pathlib.Path(args.shift_index) if args.shift_index else group_dir / "shift" / "index.csv"
    if shift_idx_path.exists():
        idx_df = pd.read_csv(shift_idx_path, dtype={"machine": str})
        status = cmp.shift_status(idx_df)
        write(status, "shift_status.csv")
        write(build_shift_group_medians(df_main, idx_df, comparisons), "shift_group_medians.csv")
        shifted = status.set_index("Machine")["score_shift"]
        write(cmp.subgroup_table(df_main, by_group["RQ 1"], shifted, seed=args.main_seed), "rq1_subgroups.csv")
    else:
        print(f"note: {shift_idx_path} not found; shift status & subgroup tables skipped")


if __name__ == "__main__":
    main()
