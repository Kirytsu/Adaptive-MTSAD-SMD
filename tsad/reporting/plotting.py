import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve

TRAIN_TAIL_DIVISOR = 10   # the timeline shows the last n_test / 10 train scores

def _set_title(plt_obj, base_title, meta):
    """Internal helper to add consistent metadata to plot titles without overlapping."""
    if meta:
        # Multiline title: Base Title in bold/larger, Meta in normal/smaller
        plt_obj.title(f"{base_title}\n{meta}", fontsize=10, pad=15, wrap=True)
    else:
        plt_obj.title(base_title, fontsize=11, pad=10)

def _get_segments(indices):
    """Helper to find contiguous segments in indices."""
    if len(indices) == 0: return []
    segments = []
    start = indices[0]
    for i in range(1, len(indices)):
        if indices[i] != indices[i-1] + 1:
            segments.append((start, indices[i-1]))
            start = indices[i]
    segments.append((start, indices[-1]))
    return segments

SCENARIO_LABELS = {
    "S1": "S1: fixed threshold, no adaptation",
    "S2": "S2: fixed threshold + test-time adaptation",
    "S3": "S3: streaming threshold, no adaptation",
    "S4-PRED": "S4: streaming threshold + adaptation (fixed-threshold gate)",
    "S4-GATE": "S4: streaming threshold + adaptation (streaming gate)",
}
THRESHOLD_LABELS = {
    "q": "quantile of validation scores",
    "pot": "POT (extreme-value tail fit)",
    "best_f1": "oracle (threshold with the best test F1)",
    "dspot": "DSPOT (streaming extreme-value)",
    "ndt": "NDT (streaming, nonparametric)",
}
SYMLOG_RATIO = 30        # top-of-axis / 90th-percentile score above which the axis is symlog
Y_TOP_QUANTILE = 0.997   # the y-axis ends just above this score quantile, not at the maximum


def describe_run(scenario, threshold_method):
    """Plain-language scenario and threshold names for the plot title."""
    base = str(scenario).upper().split("+")[0].replace("_", "-")
    parts = str(scenario).upper().split("+")
    scen = SCENARIO_LABELS.get(base, str(scenario))
    if base == "S2" and len(parts) > 1:
        scen = scen.replace("test-time adaptation", f"test-time adaptation ({parts[1].lower()})")
    key = threshold_method.lower()
    if key == "dynamic":
        key = next((k for k in ("dspot", "ndt") if k in str(scenario).lower()), "dynamic")
    if key.startswith("q") and key[1:].replace(".", "").isdigit():
        thr = f"{THRESHOLD_LABELS['q']}, {key[1:]}th percentile"
    else:
        thr = THRESHOLD_LABELS.get(key, threshold_method)
    return scen, thr


def plot_score_timeline(score_train, score_test, label_test, threshold, save_path,
                        meta=None, threshold_trace=None):
    """One score-versus-time figure: the last train scores, the test scores, the
    ground-truth anomaly shading, the threshold (fixed line or streaming trace) and the
    TP/FP/FN markers. `meta` is a dict: `model`, `machine`, `scenario`, `threshold_name`,
    `params` (one line of settings), `result` (one line of counts) and `prediction`.
    """
    if score_train is None:
        score_train = np.zeros(0)
    # The full train trace is ~10x the test one (stride-1 windows) and would squeeze test
    # into the last tenth of the axis; a short tail is enough to show the hand-over.
    score_train = np.asarray(score_train)[-max(1, len(score_test) // TRAIN_TAIL_DIVISOR):]
    score_test = np.asarray(score_test)
    n_train = len(score_train)
    n_test = len(score_test)
    total_len = n_train + n_test
    if total_len == 0:
        return

    meta = meta or {}
    full_scores = np.concatenate([score_train, score_test])
    label_test = np.asarray(label_test)
    prediction = meta.get("prediction")

    fig, ax = plt.subplots(figsize=(18, 7.5))
    ax.grid(True, alpha=0.2, linestyle='--', zorder=0)

    # The y-axis follows the bulk of the scores; a few huge outliers must not set the scale.
    has_trace = threshold_trace is not None and len(threshold_trace) == n_test
    top = float(np.quantile(full_scores, Y_TOP_QUANTILE))
    if has_trace:
        top = max(top, float(np.quantile(threshold_trace, Y_TOP_QUANTILE)))
    elif threshold is not None and 0 <= threshold <= 3 * top:
        top = max(top, float(threshold))
    top *= 1.15
    bottom = min(0.0, float(full_scores.min()))
    n_clipped = int(np.sum(full_scores > top))

    # 1. Ground-truth shading (test region only -- labels exist there)
    anom_segments = _get_segments(np.where(label_test == 1)[0])
    for i, (start_i, end_i) in enumerate(anom_segments):
        ax.axvspan(n_train + start_i, n_train + end_i + 1, facecolor='#FF0000', alpha=0.18,
                   linewidth=0, label='Ground-truth anomaly' if i == 0 else "", zorder=1)

    # 2. Score signal -- train dimmer than test, one continuous trace
    if n_train:
        ax.plot(range(n_train), score_train, color='#1565C0', alpha=0.4, linewidth=0.8,
                label='Train score (tail)', zorder=2)
    ax.plot(range(n_train, total_len), score_test, color='#1565C0', alpha=0.75,
            linewidth=1.0, label='Test score', zorder=2)

    # 3. Threshold -- streaming trace or a fixed line
    if has_trace:
        full_th = np.full(total_len, np.nan)
        full_th[n_train:] = threshold_trace
        ax.plot(full_th, color='black', linestyle='--', linewidth=1.6, alpha=0.85,
                label='Threshold (streaming)', zorder=3)
    elif threshold is not None and threshold >= 0:
        ax.axhline(threshold, color='black', linestyle='--', linewidth=1.8, alpha=0.9,
                   label=f'Threshold ({threshold:.4g})', zorder=3)

    # 4. Phase boundary
    if n_train:
        ax.axvline(n_train, color='green', linestyle='-', linewidth=2, alpha=0.5,
                   label='End of train / start of test', zorder=3)

    # 5. Decision markers (test region only; deterministic stride downsample, no RNG, so two
    # identical runs place the same markers). Points above the axis are drawn on its edge.
    def downsample(idx, max_points=1200):   # legibility limit for the markers; a plotting choice, not a result
        if len(idx) > max_points:
            step = max(1, len(idx) // max_points)
            return idx[::step][:max_points]
        return idx

    if prediction is not None:
        prediction = np.asarray(prediction)
        tp = (prediction == 1) & (label_test == 1)
        fp = (prediction == 1) & (label_test == 0)
        fn = (prediction == 0) & (label_test == 1)
        for mask, color, size, name in (
            (tp, '#2E7D32', 12, 'TP: flagged, was anomalous'),
            (fp, '#FF8F00', 18, 'FP: flagged, was normal'),
            (fn, '#D32F2F', 24, 'FN: missed anomaly'),
        ):
            idx = downsample(np.where(mask)[0])
            if len(idx) > 0:
                ax.scatter(n_train + idx, np.minimum(score_test[idx], top), color=color,
                           s=size, alpha=0.95, label=name, zorder=5)

    ax.set_xlim(0, total_len)
    # Reconstruction errors are heavy-tailed: most scores sit near zero and a few are
    # thousands of times larger. Past a ratio of SYMLOG_RATIO the axis turns logarithmic
    # above the 90th percentile and stays linear below it, so the normal band keeps its height.
    bulk = max(float(np.quantile(full_scores, 0.9)), 1e-12)
    heavy = top > SYMLOG_RATIO * bulk
    if heavy:
        ax.set_yscale('symlog', linthresh=bulk, linscale=2)
    ax.set_ylim(bottom, top)
    ax.set_xlabel("Timestep (train tail, then test)")
    ax.set_ylabel("Anomaly score (log scale)" if heavy else "Anomaly score")

    scen, thr = describe_run(meta.get("scenario", ""), meta.get("threshold_name", ""))
    where = f"SMD machine {meta['machine']}" if meta.get("machine") else ""
    head = " | ".join(x for x in (meta.get("model", ""), where, scen) if x)
    lines = [head, f"Threshold: {thr}"]
    for k in ("params", "result"):
        if meta.get(k):
            lines.append(meta[k])
    ax.set_title("\n".join(lines), fontsize=10, loc="left", pad=10)

    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=9, frameon=False,
              borderaxespad=0)
    note = ["Reading the chart", "Score: higher = more anomalous.",
            "Markers are on the test region only."]
    if n_clipped:
        note.append(f"{n_clipped} scores above the axis (max {full_scores.max():.3g});\n"
                    "their markers sit on the top edge.")
    ax.text(1.01, 0.42, "\n".join(note), transform=ax.transAxes, fontsize=8.5,
            va="top", color="#444444")
    fig.tight_layout(rect=(0, 0, 0.83, 1))
    fig.savefig(save_path)
    plt.close(fig)

def plot_ranking_curves(anomaly_score, label, prediction, save_path: Path, meta=None,
                        streaming=False):
    """Two threshold-free views of how well the scores separate anomalies from normal
    points, side by side: precision-recall (with AUPRC) and ROC (with AUROC). The star on
    each is where the threshold actually used lands, so the curves read against the run's
    real decisions."""
    valid = np.asarray(label) != -1
    y, sc = np.asarray(label)[valid], np.asarray(anomaly_score)[valid]
    if len(np.unique(y)) < 2:
        return
    pred = np.asarray(prediction)[valid]
    tp = np.sum((pred == 1) & (y == 1))
    op_recall = tp / max(np.sum(y == 1), 1)
    op_precision = tp / max(np.sum(pred == 1), 1)
    op_fpr = np.sum((pred == 1) & (y == 0)) / max(np.sum(y == 0), 1)

    precision, recall, _ = precision_recall_curve(y, sc)
    auprc = auc(recall, precision)   # trapezoid, same as the reported AUPRC
    fpr, tpr, _ = roc_curve(y, sc)
    auroc = roc_auc_score(y, sc)
    base_rate = float(np.mean(y))

    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(13, 6))
    ax_pr.plot(recall, precision, color='darkblue', linewidth=2, label=f'AUPRC = {auprc:.3f}')
    ax_pr.axhline(base_rate, color='gray', linestyle='--',
                  label=f'Guessing = {base_rate:.3f} (share of anomalous points)')
    ax_pr.scatter([op_recall], [op_precision], marker='*', s=220, color='#D32F2F', zorder=5,
                  label='Threshold used')
    ax_pr.set_title("Precision-recall: does the alert list stay clean as it grows?", fontsize=10)
    ax_pr.set_xlabel("Recall: share of the anomalous points that were flagged")
    ax_pr.set_ylabel("Precision: share of flagged points that were anomalous")
    ax_pr.set_xlim(0, 1)
    ax_pr.set_ylim(0, 1.02)

    ax_roc.plot(fpr, tpr, color='darkblue', linewidth=2, label=f'AUROC = {auroc:.3f}')
    ax_roc.plot([0, 1], [0, 1], color='gray', linestyle='--', label='Guessing = 0.500')
    ax_roc.scatter([op_fpr], [op_recall], marker='*', s=220, color='#D32F2F', zorder=5,
                   label='Threshold used')
    ax_roc.set_title("ROC: how many anomalies are caught per false alarm accepted?", fontsize=10)
    ax_roc.set_xlabel("False-alarm rate: share of normal points that were flagged")
    ax_roc.set_ylabel("Recall: share of the anomalous points that were flagged")
    ax_roc.set_xlim(0, 1)
    ax_roc.set_ylim(0, 1.02)

    for ax in (ax_pr, ax_roc):
        ax.grid(True, alpha=0.2)
        ax.legend(loc='lower right' if ax is ax_roc else 'lower left', fontsize=9)
    guide = ("Each curve sweeps every possible threshold over the test scores; better is higher "
             "(PR) or further up-left (ROC). The star is the threshold this run used.")
    if streaming:
        guide += chr(10) + "A streaming threshold moves over time, so its star can fall below the curve."
    fig.suptitle(f"{meta}" + chr(10) + guide, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(save_path)
    plt.close(fig)

def plot_feature_importance(dim_score, prediction, label, save_path: Path, meta=None, top_n=10):   # top_n: sensors shown; a plotting choice
    """
    Plot H: Feature Attribution (IPS - Importance Per Sensor), one panel per decision
    group. Raw contributions are squared errors that can sit at 10^6 with one sensor
    dominating, so each panel shows every feature's share of the group's total instead.
    """
    groups = [("TP (Detected)", (prediction == 1) & (label == 1), '#2E7D32'),
              ("FP (False Alarm)", (prediction == 1) & (label == 0), '#FF8F00'),
              ("FN (Missed)", (prediction == 0) & (label == 1), '#D32F2F')]
    groups = [g for g in groups if np.any(g[1])]
    if not groups:
        return

    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups) + 1, 5), squeeze=False)
    for ax, (name, mask, color) in zip(axes[0], groups):
        ips = np.mean(dim_score[mask], axis=0)
        share = ips / max(ips.sum(), 1e-12) * 100
        top = np.argsort(share)[::-1][:min(top_n, len(share))]
        ax.bar(range(len(top)), share[top], color=color, alpha=0.75)
        ax.set_xticks(range(len(top)))
        ax.set_xticklabels(top, rotation=45)
        ax.set_title(f"{name}, n={int(mask.sum())}", fontsize=10)
        ax.set_xlabel("Feature Index")
        ax.grid(True, axis='y', alpha=0.3)
    axes[0][0].set_ylabel("Share of Anomaly Score (%)")
    fig.suptitle("Feature Attribution: Top Contributors to Anomaly Score" +
                 (f"\n{meta.splitlines()[0]}" if meta else ""), fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)

def run_visual_suite(anomaly_score, label, prediction, threshold, art_dir: Path, meta=None,
                     anomaly_score_train=None, dim_score=None, threshold_trace=None):
    """
    Executes the research visualization suite: one composite score-timeline figure, the PR
    curve, and feature attribution when a detector reports per-feature scores. `meta` is a
    dict of `model`, `machine`, `scenario`, `threshold_name` and `params` (see
    `plot_score_timeline`).
    """
    art_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(meta or {})

    # 1. Performance line for the title
    valid = label != -1
    tp = np.sum((prediction[valid] == 1) & (label[valid] == 1))
    fp = np.sum((prediction[valid] == 1) & (label[valid] == 0))
    fn = np.sum((prediction[valid] == 0) & (label[valid] == 1))
    rate = float(np.mean(prediction[valid])) if valid.any() else 0.0
    fpr_norm = float(np.mean(prediction[(label == 0) & valid])) if np.any((label == 0) & valid) else 0.0
    meta["result"] = (f"TP {tp} | FP {fp} | FN {fn} | flagged {rate:.2%} of test points | "
                      f"false alarms on normal points {fpr_norm:.2%}")
    meta["prediction"] = prediction

    # 2. The one score-versus-time figure
    plot_score_timeline(anomaly_score_train, anomaly_score, label, threshold,
                        art_dir / "score_timeline.png", meta=meta,
                        threshold_trace=threshold_trace)

    # 3. The curves do not depend on the threshold, so the title carries only the run header.
    header = " | ".join(x for x in (meta.get("model"), f"SMD machine {meta['machine']}"
                                    if meta.get("machine") else "",
                                    describe_run(meta.get("scenario", ""), meta.get("threshold_name", ""))[0])
                        if x)
    plot_ranking_curves(anomaly_score, label, prediction, art_dir / "plot_ranking_curves.png",
                        header, streaming=threshold_trace is not None)

    if dim_score is not None:
        plot_feature_importance(dim_score, prediction, label,
                                art_dir / "plot_feature_importance.png", header)

def print_results_table(df):
    """Prints a formatted table of experiment results — one row per (machine, seed,
    scenario, model, threshold). Contamination/update ratio/separation are the
    diagnostics that explain a row without being part of the claim
    (`tsad/evaluation/metrics.py`'s `debug_metrics`), not just something in the CSV."""
    if df.empty:
        print("No results to display.")
        return
    cols = ["Scenario", "Model", "Threshold_Type", "Threshold", "Seed", "F1", "F1_PA",
            "Event_Recall", "Avg_Delay", "AUPRC", "AUROC", "TTA_Contamination",
            "Update_Ratio", "Sep_Gap", "Dataset", "Machine"]
    present = [c for c in cols if c in df.columns]
    display_df = df[present] if present else df
    try:
        from tabulate import tabulate
        print(tabulate(display_df, headers='keys', tablefmt='psql', showindex=False))
    except ModuleNotFoundError:
        print(display_df.to_string(index=False))


def print_aggregate_tables(df):
    """The three aggregations `2026-09-21-metrics-aggregation-and-the-oracle-row` asks
    for, printed after the per-machine table (`tsad/reporting/aggregate.py`)."""
    from tsad.reporting.aggregate import aggregate_results

    aggregated = aggregate_results(df)
    titles = {
        "simple": "SIMPLE (every machine/seed row is one sample)",
        "macro": "MACRO (every machine counts once, averaged over its own seeds first)",
        "micro": "MICRO (pooled confusion counts; F1_PA and AUROC/AUPRC have no micro form)",
    }
    for key, title in titles.items():
        table = aggregated[key]
        print(f"\n--- {title} ---")
        if table.empty:
            print("No rows to aggregate.")
            continue
        try:
            from tabulate import tabulate
            print(tabulate(table, headers='keys', tablefmt='psql', showindex=False,
                            floatfmt=".4f"))
        except ModuleNotFoundError:
            print(table.to_string(index=False))

def save_results_table(df, save_path: Path):
    """Saves the results dataframe to CSV."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)

