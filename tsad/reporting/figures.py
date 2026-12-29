import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from tsad.evaluation.metrics import (confusion_counts, confusion_masks, get_anomaly_segments, point_adjustment,
                                     ranking_metrics)

VAL_TAIL_DIVISOR = 10   # the timeline shows the last n_test / 10 validation scores

def _set_title(plt_obj, base_title, meta):
    """Internal helper to add consistent metadata to plot titles without overlapping."""
    if meta:
        # Multiline title: Base Title in bold/larger, Meta in normal/smaller
        plt_obj.title(f"{base_title}\n{meta}", fontsize=10, pad=15, wrap=True)
    else:
        plt_obj.title(base_title, fontsize=11, pad=10)

Y_TOP_QUANTILE = 0.997   # the y-axis ends just above this score quantile, not at the maximum


_DYN_NAMES = {"RDSPOT": "R-DSPOT", "DSPOT_RECAL": "R-DSPOT"}   # DSPOT_RECAL: label in older saved runs


def scenario_name(label):
    """The scenario in words for a figure title, from the cell's label: "S1" ->
    "Baseline", "S2+M2N2" -> "TTA (M2N2)", "S3+DYN_RDSPOT" -> "Dynamic Threshold (R-DSPOT)",
    "S4+DYN_RDSPOT+M2N2" -> "TTA (M2N2) + Dynamic Threshold (R-DSPOT)". Case-insensitive
    (artifact folders carry the lower-cased label); an unknown label is returned as is."""
    base, *parts = str(label).upper().split("+")
    tta = next((p for p in parts if not p.startswith("DYN_")), "")
    dyn = next((p[len("DYN_"):] for p in parts if p.startswith("DYN_")), "")
    dyn = _DYN_NAMES.get(dyn, dyn)
    return {
        "S1": "Baseline",
        "S2": f"TTA ({tta})",
        "S3": f"Dynamic Threshold ({dyn})",
        "S4": f"TTA ({tta}) + Dynamic Threshold ({dyn})",
        "S4-GATE": f"TTA ({tta}) + Dynamic Threshold ({dyn})",
    }.get(base, str(label))


THRESHOLD_NAMES = {"pot": "POT", "q95": "q95", "best_f1": "Oracle F1-C", "oracle_f1": "Oracle F1"}   # display only, metrics.csv keeps "Best F1"


def policy_name(meta):
    """The threshold policy of a cell for a legend or title: the streaming one from the scenario label
    ("S3+DYN_RDSPOT" -> "R-DSPOT"), else the static one from `threshold_name` (q95, POT, Oracle threshold), else ""."""
    _, *parts = str(meta.get("scenario", "")).upper().split("+")
    dyn = next((p[len("DYN_"):] for p in parts if p.startswith("DYN_")), "")
    if dyn:
        return _DYN_NAMES.get(dyn, dyn)
    name = str(meta.get("threshold_name") or "")
    return THRESHOLD_NAMES.get(name.lower(), name) if name.lower() != "dynamic" else ""


def run_title(meta):
    """The detail line under every figure title, parts left out when they do not apply:
    "MLP | Mesin 1-1 | CANDI | DSPOT" = model | machine | TTA method | threshold."""
    _, *parts = str(meta.get("scenario", "")).upper().split("+")
    tta = next((p for p in parts if not p.startswith("DYN_")), "")
    return " | ".join(x for x in (str(meta.get("model", "")), f"Mesin {meta['machine']}" if meta.get("machine") else "",
                                  tta, policy_name(meta)) if x)


def set_head(fig, title, detail="", extra=""):
    """The one title layout of every figure: a bold title, the detail line under it and, when given, a third
    line, the two smaller and centred. The room is reserved from the layout's top edge."""
    h = fig.get_figheight()
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1 - 0.08 / h, va="top")
    lines = [x for x in (detail, extra) if x]
    for k, text in enumerate(lines):
        fig.text(0.5, 1 - (0.38 + 0.24 * k) / h, text, fontsize=10, ha="center", va="top")
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - (0.5 + 0.24 * len(lines)) / h))


LEGEND_ORDER = ["Segmen Anomali", "Akhir Validasi", "q95", "POT", "Oracle threshold", "DSPOT", "R-DSPOT", "Threshold",
                "Skor pengujian (tanpa adaptasi)", "Skor pengujian (dengan adaptasi)",
                "True Positive", "False Positive", "False Negative"]


def _finish_timeline(ax, fig, val, top, bottom, n_val, n_test, title, detail, extra="", handles=None):
    """Shared axis, labels, title and legend of the timeline figures: `title`, the run's `detail` line and an optional
    `extra` line (see `set_head`). `handles`, when given, fixes the legend order: matplotlib fills the three
    columns top to bottom, so it is read column by column."""
    ax.set_xlim(0, n_val + n_test)
    # Reconstruction errors are heavy-tailed, so the axis is always symlog: linear below the
    # 90th percentile of the validation scores, logarithmic above it.
    ref = val if len(val) else np.zeros(1)
    linthresh = max(float(np.quantile(ref, 0.9)), 1e-12)
    ax.set_yscale('symlog', linthresh=linthresh, linscale=2)
    # `bottom` is the lowest score. A bounded score that never comes near 0 (Isolation Forest, PCA) starts the
    # axis just under its lowest value, so the empty band from 0 does not squash the curve.
    lifted = bottom > 0.25 * linthresh
    bottom = 0.95 * bottom if lifted else min(0.0, bottom)
    ax.set_ylim(bottom, top)
    if lifted:   # the default symlog ticks leave a range of under two decades almost unlabelled
        from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda x, _: "0" if abs(x) < 1e-12 else f"{x:.2f}".rstrip("0").rstrip(".").replace(".", ",")
        ))
        ax.yaxis.set_minor_locator(NullLocator())
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda x, _: f"{int(round(x)):,}".replace(",", ".") if abs(x - round(x)) < 1e-6 else f"{x:.1f}".replace(".", ",")
    ))
    ax.set_xlabel("Time step", fontsize=10.5)
    ax.set_ylabel("Skor anomali (skala symlog)", fontsize=10.5)
    ax.tick_params(labelsize=9.8)
    set_head(fig, title, detail, extra)
    # The legend sits below the axes, in three columns, so it never covers the scores.
    if handles is None:   # markings first, then the scores, then the outcomes: three to a column
        found = dict(zip(*reversed(ax.get_legend_handles_labels())))
        handles = [found[k] for k in LEGEND_ORDER if k in found] + [h for k, h in found.items() if k not in LEGEND_ORDER]
    legend = ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.49, -0.15),
                       ncols=max(1, -(-len(handles) // 3)), fontsize=9.2, columnspacing=1.0,
                       handletextpad=0.45, frameon=False)
    for h in legend.legend_handles:  # markers are drawn tiny; keep them readable in the legend
        if hasattr(h, "set_sizes"):
            h.set_sizes([25])


def plot_score_timeline(score_val, score_test, label_test, threshold, meta=None,
                        threshold_trace=None):
    """One score-versus-time figure: the last validation scores, the test scores, the
    ground-truth anomaly shading, the threshold (fixed line or streaming trace) and the
    TP/FP/FN markers. `meta` is a dict: `model`, `machine`, `scenario`, `threshold_name`,
    `result` (one line of counts) and `prediction`.
    Returns the `Figure`, or `None` when there is nothing to plot."""
    score_test = np.asarray(score_test)
    # The full validation trace may be several times the test one and would squeeze test
    # into a corner of the axis; a short tail is enough to show the hand-over.
    val = np.zeros(0) if score_val is None else np.asarray(score_val)[-max(1, len(score_test) // VAL_TAIL_DIVISOR):]
    n_val, n_test = len(val), len(score_test)
    total_len = n_val + n_test
    if total_len == 0:
        return None

    meta = meta or {}
    full_scores = np.concatenate([val, score_test])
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
    bottom = float(full_scores.min())
    n_clipped = int(np.sum(full_scores > top))

    # 1. Ground-truth shading (test region only -- labels exist there)
    for i, (start_i, end_i) in enumerate(get_anomaly_segments(label_test)):
        ax.axvspan(n_val + start_i, n_val + end_i, facecolor='#FF0000', alpha=0.18,
                   linewidth=0, label='Segmen Anomali' if i == 0 else "", zorder=1)

    # 2. Score signal -- validation dimmer than test
    if n_val:
        ax.plot(range(n_val), val, color='#1565C0', alpha=0.4, linewidth=0.8, zorder=2)
    ax.plot(range(n_val, total_len), score_test, color='#1565C0', alpha=0.75, linewidth=1.0, zorder=2)

    # 3. Threshold -- streaming trace or a fixed line
    if has_trace:
        full_th = np.full(total_len, np.nan)
        full_th[n_val:] = threshold_trace
        ax.plot(full_th, color='black', linewidth=1.6, alpha=0.85,
                label=policy_name(meta) or 'Threshold', zorder=3)
    elif threshold is not None and threshold >= 0:
        ax.axhline(threshold, color='black', linewidth=1.8, alpha=0.9,
                   label=policy_name(meta) or 'Threshold', zorder=3)

    # 4. Phase boundary
    if n_val:
        ax.axvline(n_val, color='black', linestyle=':', linewidth=1.5,
                   label='Akhir Validasi', zorder=3)

    # 5. Decision markers (test region only), every one of them. Points above the axis are drawn on its edge.
    if prediction is not None:
        masks = confusion_masks(label_test, np.asarray(prediction))
        for mask, color, size, name in (
            (masks["TP"], '#2E7D32', 10, 'True Positive'),
            (masks["FP"], '#FF8F00', 10, 'False Positive'),
            (masks["FN"], '#D32F2F', 10, 'False Negative'),
        ):
            idx = np.where(mask)[0]
            if len(idx) > 0:
                ax.scatter(n_val + idx, np.minimum(score_test[idx], top), color=color,
                           s=size, linewidths=0, alpha=0.95, label=name, zorder=5)

    _finish_timeline(ax, fig, val, top, bottom, n_val, n_test, "Timeline Skor Anomali", run_title(meta),
                     meta.get("result", ""))
    if n_clipped:
        print(f"    [figure] {run_title(meta)}: {n_clipped} scores above the axis "
              f"(max {full_scores.max():.3g}); their markers sit on the top edge.")
    return fig

def plot_adaptation_timeline(score_val, score_test, score_baseline, label_test, threshold,
                             meta=None, threshold_trace=None):
    """Test scores before (the frozen model, S1's) and after adaptation on one axis, with the last
    validation scores, the ground-truth shading and the threshold. For the cells that adapt (S2, S4):
    the gap between the two test traces is what the update changed. Same axis rules as
    `plot_score_timeline`. Returns the `Figure`, or `None` when there is nothing to plot."""
    score_test = np.asarray(score_test)
    score_baseline = np.asarray(score_baseline)
    if len(score_test) == 0 or len(score_baseline) != len(score_test):
        return None
    val = np.zeros(0) if score_val is None else np.asarray(score_val)
    val = val[-max(1, len(score_test) // VAL_TAIL_DIVISOR):]
    n_val, n_test = len(val), len(score_test)
    meta = meta or {}
    every = np.concatenate([val, score_baseline, score_test])

    fig, ax = plt.subplots(figsize=(10, 5.8), layout="constrained")
    ax.grid(True, alpha=0.2, linestyle='--', zorder=0)
    for i, (start_i, end_i) in enumerate(get_anomaly_segments(np.asarray(label_test))):
        ax.axvspan(n_val + start_i, n_val + end_i, facecolor='#FF0000', alpha=0.18,
                   linewidth=0, label='Segmen Anomali' if i == 0 else "", zorder=1)
    if n_val:
        ax.plot(range(n_val), val, color='#1565C0', alpha=0.4, linewidth=0.8, zorder=2)
        ax.axvline(n_val, color='black', linestyle=':', linewidth=1.5, label='Akhir Validasi', zorder=3)
    x = np.arange(n_val, n_val + n_test)
    ax.plot(x, score_baseline, color='#1565C0', alpha=0.75, linewidth=1.0,
            label='Skor pengujian (tanpa adaptasi)', zorder=2)
    ax.plot(x, score_test, color='#FF8F00', alpha=0.9, linewidth=1.0,
            label='Skor pengujian (dengan adaptasi)', zorder=3)

    top = float(np.quantile(every, Y_TOP_QUANTILE))
    if threshold_trace is not None and len(threshold_trace) == n_test:
        trace = np.full(n_val + n_test, np.nan)
        trace[n_val:] = threshold_trace
        ax.plot(trace, color='black', linewidth=1.6, alpha=0.85,
                label=policy_name(meta) or 'Threshold', zorder=4)
        top = max(top, float(np.quantile(threshold_trace, Y_TOP_QUANTILE)))
    elif threshold is not None and 0 <= threshold <= 3 * top:
        ax.axhline(threshold, color='black', linewidth=1.8, alpha=0.9,
                   label=policy_name(meta) or 'Threshold', zorder=4)
        top = max(top, float(threshold))
    _finish_timeline(ax, fig, val, top * 1.15, float(every.min()), n_val, n_test,
                     "Skor Anomali dengan TTA", run_title(meta))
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
    set_head(fig, "Kurva Precision-Recall dan ROC", title or "")
    return fig

def plot_feature_importance(dim_score, prediction, label, meta=None, top_n=10):   # top_n: sensors shown; a plotting choice
    """
    Plot H: Feature Attribution (IPS - Importance Per Sensor), one panel per decision
    group. Raw contributions are squared errors that can sit at 10^6 with one sensor
    dominating, so each panel shows every feature's share of the group's total instead.
    Returns the `Figure`, or `None` when there is nothing to plot.
    """
    masks = confusion_masks(label, prediction)
    groups = [("True Positive", masks["TP"], '#2E7D32'),
              ("False Positive", masks["FP"], '#FF8F00'),
              ("False Negative", masks["FN"], '#D32F2F'),
              ("True Negative", masks["TN"], '#1565C0')]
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
        ax.set_xticklabels(top + 1, rotation=45)
    for ax in axes[1]:
        ax.set_xlabel("Fitur", fontsize=11)
    for ax in axes[:, 0]:
        ax.set_ylabel("Kontribusi Skor (%)", fontsize=11)
    set_head(fig, "Feature Importance", meta or "")
    return fig

def run_visual_suite(anomaly_score, label, prediction, threshold, meta=None,
                     anomaly_score_val=None, dim_score=None, threshold_trace=None,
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
    tp, fp = counts["TP"], counts["FP"]
    rate = float(np.mean(prediction[valid])) if valid.any() else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1, f1c = threshold_scores(label, prediction)
    meta["result"] = f"Alarm rate {rate:.2%} | Precision {precision:.3f} | F1 {f1:.3f} | Composite F-score {f1c:.3f}"
    meta["prediction"] = prediction

    # 2. The one score-versus-time figure
    fig = plot_score_timeline(anomaly_score_val, anomaly_score, label, threshold,
                              meta=meta, threshold_trace=threshold_trace)
    if fig is not None:
        figures["score_timeline"] = fig

    # Only the cells that adapt pass `baseline_score`: the frozen model's test scores, beside the adapted ones.
    if baseline_score is not None:
        fig = plot_adaptation_timeline(anomaly_score_val, anomaly_score, baseline_score, label, threshold,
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


def threshold_scores(label, prediction):
    """(F1-score, Composite F-score) of one prediction on the test points, label -1 left out. The composite is the
    harmonic mean of the point precision and the point-adjusted recall: a segment counts fully once one of its points
    is flagged. Same definitions as `classification_metrics` (`F1`, `F1_c_PA`)."""
    label, prediction = np.asarray(label), np.asarray(prediction)
    keep = label != -1
    y, p = label[keep].astype(int), prediction[keep].astype(int)
    hmean = lambda a, b: 2 * a * b / (a + b) if a + b > 0 else 0.0
    if not (y == 1).any() or not p.any():
        return 0.0, 0.0
    precision = float(p[y == 1].sum() / p.sum())
    recall = float(p[y == 1].mean())
    recall_pa = float(point_adjustment(y, p)[y == 1].mean())
    return hmean(precision, recall), hmean(precision, recall_pa)


# The score keeps the timeline's blue, so no threshold is blue. Both non-operational oracle
# thresholds share dashed line styles; operational thresholds stay solid.
THRESHOLD_STYLE = {"q95": "#424242", "POT": "#6A1B9A", "Best F1": "#EF6C00",
                   "Oracle F1": "#C2185B", "DSPOT": "#795548", "R-DSPOT": "#00897B"}
THRESHOLD_LINESTYLE = {"Best F1": (0, (6, 3)), "Oracle F1": (0, (3, 2))}


def plot_threshold_comparison(score_val, score_test, label_test, thresholds, scores, meta=None):
    """One machine and model in the score timeline's layout: validation then test scores with every threshold drawn
    over them as a solid line, and each threshold's F1 and composite F-score in its legend entry. `thresholds`
    maps a name in `THRESHOLD_STYLE` to a constant (a line) or an array the length of the test scores (a step line);
    `scores` maps the name to `(F1-score, Composite F-score)`. The legend reads in three columns: the markings, the
    static thresholds, the dynamic ones. Returns the `Figure`, or `None` when there is nothing to plot."""
    score_test = np.asarray(score_test)
    val = np.zeros(0) if score_val is None else np.asarray(score_val)[-max(1, len(score_test) // VAL_TAIL_DIVISOR):]
    n_val, n_test = len(val), len(score_test)
    if n_test == 0:
        return None
    every = np.concatenate([val, score_test])
    top = float(np.quantile(every, Y_TOP_QUANTILE))
    fig, ax = plt.subplots(figsize=(7.6, 4.55), layout="constrained")
    ax.grid(True, alpha=0.2, linestyle='--', zorder=0)
    markings = []
    for i, (a, b) in enumerate(get_anomaly_segments(np.asarray(label_test))):
        span = ax.axvspan(n_val + a, n_val + b, facecolor='#FF0000', alpha=0.18, linewidth=0, label='Segmen Anomali',
                          zorder=1)
        if i == 0:
            markings.append(span)
    if n_val:
        ax.plot(range(n_val), val, color='#1565C0', alpha=0.4, linewidth=0.8, zorder=2)
    ax.plot(range(n_val, n_val + n_test), score_test, color='#1565C0', alpha=0.75, linewidth=1.0, zorder=2)
    anomalous = np.flatnonzero(np.asarray(label_test) == 1)
    if len(anomalous):
        markings.append(ax.scatter(n_val + anomalous, score_test[anomalous], color='#D32F2F', s=6,
                                   label='Titik Anomali', zorder=3))
    if n_val:
        markings.append(ax.axvline(n_val, color='black', linestyle=':', linewidth=1.5, label='Akhir Validasi', zorder=3))
    lines = {}
    for name, value in thresholds.items():
        f1, comp = scores[name]
        disp = THRESHOLD_NAMES.get(name.lower().replace(' ', '_'), name)
        label = f"{disp} ({f1:.3f} / {comp:.3f})".replace(".", ",")
        ls = THRESHOLD_LINESTYLE.get(name, "-")
        lw = 1.85 if name in THRESHOLD_LINESTYLE else 1.6
        if np.ndim(value) == 0:
            lines[name] = ax.axhline(float(value), color=THRESHOLD_STYLE[name], linestyle=ls, linewidth=lw, label=label, zorder=4)
            if float(value) <= 3 * top:
                top = max(top, float(value))
        else:
            lines[name] = ax.step(np.arange(n_val, n_val + n_test), value, where="post", color=THRESHOLD_STYLE[name],
                                  linestyle=ls, linewidth=lw, label=label, zorder=4)[0]
            top = max(top, float(np.quantile(value, Y_TOP_QUANTILE)))
    blank = plt.Line2D([], [], linestyle="none", label=" ")
    column = lambda items: (items + [blank] * 3)[:3]
    handles = (column(markings) + column([lines[n] for n in ("q95", "POT", "Best F1") if n in lines])
               + [lines[n] for n in ("Oracle F1", "DSPOT", "R-DSPOT") if n in lines])
    _finish_timeline(ax, fig, val, top * 1.15, float(every.min()), n_val, n_test,
                     "Perbandingan Threshold", run_title(meta or {}), handles=handles)
    return fig
