import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from tsad.evaluation.metrics import confusion_counts, confusion_masks, get_anomaly_segments, ranking_metrics

TRAIN_TAIL_DIVISOR = 10   # the timeline shows the last n_test / 10 train scores

def _set_title(plt_obj, base_title, meta):
    """Internal helper to add consistent metadata to plot titles without overlapping."""
    if meta:
        # Multiline title: Base Title in bold/larger, Meta in normal/smaller
        plt_obj.title(f"{base_title}\n{meta}", fontsize=10, pad=15, wrap=True)
    else:
        plt_obj.title(base_title, fontsize=11, pad=10)

SYMLOG_RATIO = 30        # top-of-axis / 90th-percentile score above which the axis is symlog
Y_TOP_QUANTILE = 0.997   # the y-axis ends just above this score quantile, not at the maximum


def scenario_name(label):
    """The scenario in words for a figure title, from the cell's label: "S1" ->
    "Baseline", "S2+M2N2" -> "TTA (M2N2)", "S3+DYN_NDT" -> "Dynamic Threshold (NDT)",
    "S4-GATE+DYN_NDT+M2N2" -> "TTA (M2N2) + Dynamic Threshold (NDT)". Case-insensitive
    (artifact folders carry the lower-cased label); an unknown label is returned as is."""
    base, *parts = str(label).upper().split("+")
    tta = next((p for p in parts if not p.startswith("DYN_")), "")
    dyn = next((p[len("DYN_"):] for p in parts if p.startswith("DYN_")), "")
    return {
        "S1": "Baseline",
        "S2": f"TTA ({tta})",
        "S3": f"Dynamic Threshold ({dyn})",
        "S4-GATE": f"TTA ({tta}) + Dynamic Threshold ({dyn})",
    }.get(base, str(label))


def run_title(meta):
    """The first title line of every figure: dataset and machine | model | scenario."""
    where = f"SMD machine {meta['machine']}" if meta.get("machine") else ""
    return " | ".join(x for x in (where, meta.get("model", ""),
                                  scenario_name(meta["scenario"]) if meta.get("scenario") else "") if x)


def plot_score_timeline(score_train, score_test, label_test, threshold, meta=None,
                        threshold_trace=None):
    """One score-versus-time figure: the last train scores, the test scores, the
    ground-truth anomaly shading, the threshold (fixed line or streaming trace) and the
    TP/FP/FN markers. `meta` is a dict: `model`, `machine`, `scenario`, `threshold_name`,
    `result` (one line of counts) and `prediction`.
    Returns the `Figure`, or `None` when there is nothing to plot."""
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
        return None

    meta = meta or {}
    full_scores = np.concatenate([score_train, score_test])
    label_test = np.asarray(label_test)
    prediction = meta.get("prediction")

    fig, ax = plt.subplots(figsize=(10, 5.8), layout="constrained")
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
    anom_segments = get_anomaly_segments(label_test)
    for i, (start_i, end_i) in enumerate(anom_segments):
        ax.axvspan(n_train + start_i, n_train + end_i, facecolor='#FF0000', alpha=0.18,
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
        masks = confusion_masks(label_test, prediction)
        for mask, color, size, name in (
            (masks["TP"], '#2E7D32', 12, 'TP: flagged, was anomalous'),
            (masks["FP"], '#FF8F00', 18, 'FP: flagged, was normal'),
            (masks["FN"], '#D32F2F', 24, 'FN: missed anomaly'),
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
    ax.set_xlabel("Timestep (train tail, then test)", fontsize=11)
    ax.set_ylabel("Anomaly score (log scale)" if heavy else "Anomaly score", fontsize=11)
    ax.tick_params(labelsize=10)

    lines = [run_title(meta)]
    if meta.get("result"):
        lines.append(meta["result"])
    fig.suptitle("Anomaly Score Timeline", fontsize=13, fontweight="bold")
    ax.set_title(chr(10).join(lines), fontsize=10, loc="left")

    # The legend sits below the axes, in three columns, so it never covers the scores.
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncols=3, fontsize=9, frameon=False)
    if n_clipped:
        print(f"    [figure] {run_title(meta)}: {n_clipped} scores above the axis "
              f"(max {full_scores.max():.3g}); their markers sit on the top edge.")
    return fig

def plot_adaptation_timeline(score_train, score_test, score_baseline, label_test, threshold,
                             meta=None, threshold_trace=None):
    """Test scores before (the frozen model, S1's) and after adaptation on one axis, with the last
    train scores, the ground-truth shading and the threshold. For the cells that adapt (S2, S4):
    the gap between the two test traces is what the update changed. Same axis rules as
    `plot_score_timeline`. Returns the `Figure`, or `None` when there is nothing to plot."""
    score_test = np.asarray(score_test)
    score_baseline = np.asarray(score_baseline)
    if len(score_test) == 0 or len(score_baseline) != len(score_test):
        return None
    train = np.zeros(0) if score_train is None else np.asarray(score_train)
    train = train[-max(1, len(score_test) // TRAIN_TAIL_DIVISOR):]
    n_train, n_test = len(train), len(score_test)
    meta = meta or {}
    every = np.concatenate([train, score_baseline, score_test])

    fig, ax = plt.subplots(figsize=(10, 5.8), layout="constrained")
    ax.grid(True, alpha=0.2, linestyle='--', zorder=0)
    for i, (start_i, end_i) in enumerate(get_anomaly_segments(np.asarray(label_test))):
        ax.axvspan(n_train + start_i, n_train + end_i, facecolor='#FF0000', alpha=0.18,
                   linewidth=0, label='Ground-truth anomaly' if i == 0 else "", zorder=1)
    if n_train:
        ax.plot(range(n_train), train, color='#1565C0', alpha=0.4, linewidth=0.8,
                label='Train score (tail)', zorder=2)
        ax.axvline(n_train, color='green', linewidth=2, alpha=0.5,
                   label='End of train / start of test', zorder=3)
    x = np.arange(n_train, n_train + n_test)
    ax.plot(x, score_baseline, color='#1565C0', alpha=0.75, linewidth=1.0,
            label='Test score (no adaptation)', zorder=2)
    ax.plot(x, score_test, color='#FF8F00', alpha=0.9, linewidth=1.0,
            label='Test score (with adaptation)', zorder=3)

    top = float(np.quantile(every, Y_TOP_QUANTILE))
    if threshold_trace is not None and len(threshold_trace) == n_test:
        trace = np.full(n_train + n_test, np.nan)
        trace[n_train:] = threshold_trace
        ax.plot(trace, color='black', linestyle='--', linewidth=1.6, alpha=0.85,
                label='Threshold (streaming)', zorder=4)
        top = max(top, float(np.quantile(threshold_trace, Y_TOP_QUANTILE)))
    elif threshold is not None and 0 <= threshold <= 3 * top:
        ax.axhline(threshold, color='black', linestyle='--', linewidth=1.8, alpha=0.9,
                   label=f'Threshold ({threshold:.4g})', zorder=4)
        top = max(top, float(threshold))
    top *= 1.15
    bulk = max(float(np.quantile(every, 0.9)), 1e-12)
    heavy = top > SYMLOG_RATIO * bulk
    if heavy:
        ax.set_yscale('symlog', linthresh=bulk, linscale=2)
    ax.set_xlim(0, n_train + n_test)
    ax.set_ylim(min(0.0, float(every.min())), top)
    ax.set_xlabel("Timestep (train tail, then test)", fontsize=11)
    ax.set_ylabel("Anomaly score (log scale)" if heavy else "Anomaly score", fontsize=11)
    fig.suptitle("Anomaly Score Before and After Adaptation", fontsize=13, fontweight="bold")
    ax.set_title(run_title(meta), fontsize=10, loc="left")
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncols=3, fontsize=9, frameon=False)
    return fig


def plot_ranking_curves(anomaly_score, label, title=None):
    """Two threshold-free views of how well the scores separate anomalies from normal
    points, side by side: the precision-recall curve (AUPRC) and the ROC curve (AUROC).
    Neither depends on a threshold, so none is drawn. `title` is the figure's header line.
    Returns the `Figure`, or `None` when there is nothing to plot."""
    valid = np.asarray(label) != -1
    y, sc = np.asarray(label)[valid], np.asarray(anomaly_score)[valid]
    if len(np.unique(y)) < 2:
        return None

    precision, recall, _ = precision_recall_curve(y, sc)
    fpr, tpr, _ = roc_curve(y, sc)
    ranking = ranking_metrics(y, sc)   # the reported AUPRC and AUROC, not a recomputation

    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    ax_pr.plot(recall, precision, color='darkblue', linewidth=2,
               label=f'AUPRC = {ranking["AUPRC"]:.3f}')
    ax_pr.set_title("Area Under the Precision-Recall Curve (AUPRC)", fontsize=11)
    ax_pr.set_xlabel("Recall", fontsize=12)
    ax_pr.set_ylabel("Precision", fontsize=12)

    ax_roc.plot(fpr, tpr, color='darkblue', linewidth=2, label=f'AUROC = {ranking["AUROC"]:.3f}')
    ax_roc.plot([0, 1], [0, 1], color='gray', linestyle='--', label='Chance')
    ax_roc.set_title("Area Under the ROC Curve (AUROC)", fontsize=11)
    ax_roc.set_xlabel("False positive rate", fontsize=12)
    ax_roc.set_ylabel("True positive rate", fontsize=12)

    for ax in (ax_pr, ax_roc):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(True, alpha=0.2)
        ax.tick_params(labelsize=11)
        ax.legend(loc='lower right' if ax is ax_roc else 'lower left', fontsize=11)
    if title:
        fig.suptitle(title, fontsize=12)
    return fig

def plot_feature_importance(dim_score, prediction, label, meta=None, top_n=10):   # top_n: sensors shown; a plotting choice
    """
    Plot H: Feature Attribution (IPS - Importance Per Sensor), one panel per decision
    group. Raw contributions are squared errors that can sit at 10^6 with one sensor
    dominating, so each panel shows every feature's share of the group's total instead.
    Returns the `Figure`, or `None` when there is nothing to plot.
    """
    masks = confusion_masks(label, prediction)
    groups = [("TP (Detected)", masks["TP"], '#2E7D32'),
              ("FP (False Alarm)", masks["FP"], '#FF8F00'),
              ("FN (Missed)", masks["FN"], '#D32F2F'),
              ("TN (Correct Rejection)", masks["TN"], '#1565C0')]
    if not any(np.any(g[1]) for g in groups):
        return None

    # A fixed 2 x 2 grid, so the figure stays compact and every group has its place.
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), layout="constrained")
    for ax, (name, mask, color) in zip(axes.ravel(), groups):
        ax.set_title(f"{name}, n={int(mask.sum())}", fontsize=11)
        ax.grid(True, axis='y', alpha=0.3)
        ax.tick_params(labelsize=10)
        if not np.any(mask):
            ax.text(0.5, 0.5, "no points", ha="center", va="center", fontsize=11,
                    transform=ax.transAxes)
            continue
        ips = np.mean(dim_score[mask], axis=0)
        share = ips / max(ips.sum(), 1e-12) * 100
        top = np.argsort(share)[::-1][:min(top_n, len(share))]
        ax.bar(range(len(top)), share[top], color=color, alpha=0.75)
        ax.set_xticks(range(len(top)))
        ax.set_xticklabels(top, rotation=45)
    for ax in axes[1]:
        ax.set_xlabel("Feature index", fontsize=11)
    for ax in axes[:, 0]:
        ax.set_ylabel("Share of anomaly score (%)", fontsize=11)
    if meta:
        fig.suptitle(meta, fontsize=12)
    return fig

def run_visual_suite(anomaly_score, label, prediction, threshold, meta=None,
                     anomaly_score_train=None, dim_score=None, threshold_trace=None,
                     baseline_score=None) -> dict:
    """
    Builds the research visualization suite: one composite score-timeline figure, the PR
    curve, and feature attribution when a detector reports per-feature scores. `meta` is a
    dict of `model`, `machine` and `scenario` (see `plot_score_timeline`). Returns `{name: Figure}` for the caller
    (the artifact writer) to save; a name is left out when its plot had nothing to draw.
    """
    meta = dict(meta or {})
    figures = {}

    # 1. Performance line for the title
    valid = label != -1
    counts = confusion_counts(label[valid], prediction[valid])
    tp, fp, fn, tn = counts["TP"], counts["FP"], counts["FN"], counts["TN"]
    rate = float(np.mean(prediction[valid])) if valid.any() else 0.0
    fpr_norm = float(np.mean(prediction[(label == 0) & valid])) if np.any((label == 0) & valid) else 0.0
    meta["result"] = (f"TP {tp} | FP {fp} | FN {fn} | TN {tn} | flagged {rate:.2%} of test points | "
                      f"false alarms on normal points {fpr_norm:.2%}")
    meta["prediction"] = prediction

    # 2. The one score-versus-time figure
    fig = plot_score_timeline(anomaly_score_train, anomaly_score, label, threshold,
                              meta=meta, threshold_trace=threshold_trace)
    if fig is not None:
        figures["score_timeline"] = fig

    # Only the cells that adapt pass `baseline_score`: the frozen model's test scores, beside the adapted ones.
    if baseline_score is not None:
        fig = plot_adaptation_timeline(anomaly_score_train, anomaly_score, baseline_score, label, threshold,
                                       meta=meta, threshold_trace=threshold_trace)
        if fig is not None:
            figures["score_timeline_adapted"] = fig

    # 3. The curves do not depend on the threshold; every figure carries the same header.
    header = run_title(meta)
    fig = plot_ranking_curves(anomaly_score, label, title=header)
    if fig is not None:
        figures["plot_ranking_curves"] = fig

    if dim_score is not None:
        fig = plot_feature_importance(dim_score, prediction, label, meta=header)
        if fig is not None:
            figures["plot_feature_importance"] = fig

    return figures
