import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from sklearn.metrics import auc, precision_recall_curve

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

def plot_score_timeline(score_train, score_test, label_test, threshold, save_path,
                        meta=None, train_mu=0.0, train_std=1.0, threshold_trace=None):
    """One composite score-versus-time figure, replacing the previous four overlapping
    ones (detection_summary, drift_analysis, plot_cdf, full_timeline -- ticket 18):
    the train->test score trace, the GT-anomaly shading, the threshold (static line or
    streaming trace), and the TP/FP/FN decision markers, all on one axis instead of split
    across separate, redundant plots of the same signal.
    """
    if score_train is None:
        score_train = np.zeros(0)
    # The full train trace is ~10x the test one (stride-1 windows) and would squeeze test
    # into the last tenth of the axis; a short tail is enough to show the hand-over.
    score_train = np.asarray(score_train)[-max(1, len(score_test) // TRAIN_TAIL_DIVISOR):]
    n_train = len(score_train)
    n_test = len(score_test)
    total_len = n_train + n_test
    if total_len == 0:
        return

    full_scores = np.concatenate([score_train, score_test])
    label_test = np.asarray(label_test)
    prediction = meta.get("prediction") if isinstance(meta, dict) else None

    plt.figure(figsize=(18, 7))
    plt.grid(True, alpha=0.2, linestyle='--', zorder=0)

    # 1. GT shading (test region only -- labels exist there)
    anom_segments = _get_segments(np.where(label_test == 1)[0])
    for start_i, end_i in anom_segments:
        plt.axvspan(n_train + start_i, n_train + end_i, facecolor='#FF0000', alpha=0.18,
                    edgecolor='#FF0000', linewidth=0.5,
                    label='Ground Truth (Anomaly)' if start_i == anom_segments[0][0] else "")

    # 2. Train-mean reference band
    plt.axhline(train_mu, color='#1565C0', linestyle=':', alpha=0.6, linewidth=1.5,
                label='Train Mean Baseline', zorder=1)
    plt.fill_between(range(total_len), train_mu - train_std, train_mu + train_std,
                     color='#1565C0', alpha=0.08, label='Train 1-Std Band', zorder=1)

    # 3. Score signal -- train dimmer than test, one continuous trace
    if n_train:
        plt.plot(range(n_train), score_train, color='#1565C0', alpha=0.4, linewidth=0.8,
                  label='Train Score', zorder=2)
    plt.plot(range(n_train, total_len), score_test, color='#1565C0', alpha=0.7,
              linewidth=1.0, label='Test Score', zorder=2)

    # 4. Threshold -- dynamic trace if streaming, else a static line
    if threshold_trace is not None and len(threshold_trace) == n_test:
        full_th = np.full(total_len, np.nan)
        full_th[n_train:] = threshold_trace
        plt.plot(full_th, color='black', linestyle='--', linewidth=1.8, alpha=0.8,
                 label='Dynamic Threshold', zorder=3)
    elif threshold is not None and threshold >= 0:
        plt.axhline(threshold, color='black', linestyle='--', linewidth=2.0, alpha=0.9,
                    label=f'Threshold ({threshold:.4f})', zorder=3)

    # 5. Decision markers (test region only -- deterministic stride downsample, no RNG,
    # so two identical runs place the exact same markers).
    def downsample(idx, max_points=1200):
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
            (tp, '#2E7D32', 12, 'TP (Detected)'),
            (fp, '#FF8F00', 18, 'FP (False Alarm)'),
            (fn, '#D32F2F', 24, 'FN (Missed)'),
        ):
            idx = downsample(np.where(mask)[0])
            if len(idx) > 0:
                plt.scatter(n_train + idx, score_test[idx], color=color, s=size,
                            alpha=1.0 if name == 'FN (Missed)' else 0.9, label=name, zorder=5)

    # 6. Phase separation + y-axis scaling
    if n_train:
        plt.axvline(n_train, color='green', linestyle='-', linewidth=2, alpha=0.5,
                    label='End of Training / Start of Test')
    plt.xlim(0, total_len)
    # Squared-error scores span many decades and the normal band sits at the bottom, so
    # the linear region of a symlog axis is sized to where most scores are (their 90th
    # percentile), not to the threshold, which sits far above the normal band.
    linthresh = max(float(np.quantile(np.abs(full_scores), 0.9)), 1e-12)
    if np.max(np.abs(full_scores)) > 10 * linthresh:
        plt.yscale('symlog', linthresh=linthresh, linscale=5)
        plt.ylim(bottom=min(0.0, float(full_scores.min())))
        plt.ylabel("Anomaly Score (SymLog Scale)")
    else:
        plt.ylabel("Anomaly Score")

    title_meta = meta.get("text") if isinstance(meta, dict) else meta
    _set_title(plt, "Score Timeline: Train -> Test, Threshold & Decisions", title_meta)
    plt.xlabel("Timestep")
    plt.legend(loc='upper left', ncol=3, fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_pr_curve(anomaly_score, label, save_path: Path, meta=None):
    """
    Plot E: Precision-Recall Curve
    """
    if len(np.unique(label)) < 2:
        return
        
    precision, recall, _ = precision_recall_curve(label, anomaly_score)
    auprc = auc(recall, precision)   # trapezoid, same as the reported AUPRC
    baseline = np.mean(label)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='darkblue', label=f'AUPRC = {auprc:.4f}', linewidth=2)
    plt.axhline(baseline, color='gray', linestyle='--', label=f'Random Baseline ({baseline:.4f})')
    
    _set_title(plt, "Precision-Recall Curve", meta)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_feature_importance(dim_score, prediction, label, save_path: Path, meta=None, top_n=10):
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
                     anomaly_score_train=None, dim_score=None, train_mu=0.0, train_std=1.0,
                     threshold_trace=None):
    """
    Executes the research visualization suite: one composite score-timeline figure (which
    subsumes the old detection-summary/drift-analysis/CDF/full-timeline set), the PR
    curve, and feature attribution when a detector reports per-feature scores.
    """
    art_dir.mkdir(parents=True, exist_ok=True)

    # 1. Performance metadata
    valid = label != -1
    tp = np.sum((prediction[valid] == 1) & (label[valid] == 1))
    fp = np.sum((prediction[valid] == 1) & (label[valid] == 0))
    fn = np.sum((prediction[valid] == 0) & (label[valid] == 1))
    rate = float(np.mean(prediction[valid])) if valid.any() else 0.0
    fpr_norm = float(np.mean(prediction[(label == 0) & valid])) if np.any((label == 0) & valid) else 0.0
    full_meta = (meta if meta else "") + f" | Rate={rate:.4f} TP={tp} FP={fp} FN={fn} | FPR_norm={fpr_norm:.2%}"

    # 2. The one score-versus-time figure
    plot_score_timeline(anomaly_score_train, anomaly_score, label, threshold,
                        art_dir / "score_timeline.png",
                        meta={"text": full_meta, "prediction": prediction},
                        train_mu=train_mu, train_std=train_std,
                        threshold_trace=threshold_trace)

    # 3. Threshold-independent ranking quality
    # The curve is threshold-independent: the decision counts in full_meta do not belong
    # on it, only the first line of the header (which run this is).
    plot_pr_curve(anomaly_score, label, art_dir / "plot_pr_curve.png",
                  meta.splitlines()[0] if meta else None)

    if dim_score is not None:
        plot_feature_importance(dim_score, prediction, label,
                                art_dir / "plot_feature_importance.png", meta)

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

