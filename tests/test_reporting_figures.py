"""One composite score-versus-time figure plus a precision-recall curve
replace the redundant four-plot set (detection_summary/drift_analysis/plot_cdf/
full_timeline all showed overlapping views of the same score-vs-time signal); marker
downsampling stays deterministic (no RNG at all, so nothing needs a seed to reproduce);
axes are labelled in timesteps, the evaluation unit; two identical runs produce
identical figures.

Seam under test: `tsad.reporting.run_visual_suite`, which now returns `{name: Figure}`
for the caller to save — `experiments/artifacts.py::ArtifactWriter.save` is the real
caller; this test saves the returned figures itself to exercise the same contract
without a pipeline run.

Run: python tests/test_reporting_figures.py
"""
import pathlib
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.reporting import run_visual_suite  # noqa: E402
from tsad.reporting.figures import run_title, scenario_name, threshold_scores  # noqa: E402

SCRATCH = ROOT / "runs" / "_unittest_reporting_figures"


def _synthetic(seed=0, n_train=200, n_test=150):
    rng = np.random.default_rng(seed)
    score_train = rng.normal(size=n_train).astype(np.float32)
    score_test = rng.normal(size=n_test).astype(np.float32)
    label = np.zeros(n_test, dtype=np.int32)
    label[50:60] = 1
    score_test[50:60] += 8.0
    prediction = (score_test > 2.0).astype(np.int32)
    return score_train, score_test, label, prediction


def _make(tag: str):
    score_train, score_test, label, prediction = _synthetic()
    art_dir = SCRATCH / tag
    art_dir.mkdir(parents=True, exist_ok=True)
    figures = run_visual_suite(
        score_test, label, prediction, threshold=2.0,
        meta={"model": "unit", "machine": "0-0", "scenario": "S1", "threshold_name": "q99", "params": "unit test"}, anomaly_score_val=score_train, dim_score=None,
        threshold_trace=None,
    )
    for name, fig in figures.items():
        fig.savefig(art_dir / f"{name}.png")
        plt.close(fig)
    return art_dir


def test_only_the_composite_timeline_and_the_pr_curve_are_produced():
    art_dir = _make("set")
    try:
        produced = {p.name for p in art_dir.glob("*.png")}
        assert produced == {"score_timeline.png", "plot_ranking_curves.png"}, produced
        for stale in ("detection_summary.png", "drift_analysis.png",
                      "plot_cdf.png", "full_timeline.png"):
            assert not (art_dir / stale).exists(), f"{stale} should no longer be produced"
    finally:
        shutil.rmtree(SCRATCH, ignore_errors=True)


def test_feature_importance_is_still_produced_when_a_detector_reports_dims():
    score_train, score_test, label, prediction = _synthetic()
    dim_score = np.abs(np.random.default_rng(1).normal(size=(len(score_test), 4)))
    art_dir = SCRATCH / "dims"
    try:
        figures = run_visual_suite(
            score_test, label, prediction, threshold=2.0,
            meta={"model": "unit", "machine": "0-0", "scenario": "S1", "threshold_name": "q99", "params": "unit test"}, anomaly_score_val=score_train, dim_score=dim_score,
        )
        assert "plot_feature_importance" in figures
        for fig in figures.values():
            plt.close(fig)
    finally:
        shutil.rmtree(SCRATCH, ignore_errors=True)


def test_two_identical_runs_produce_byte_identical_figures():
    try:
        dir_a = _make("run_a")
        dir_b = _make("run_b")
        for name in ("score_timeline.png", "plot_ranking_curves.png"):
            bytes_a = (dir_a / name).read_bytes()
            bytes_b = (dir_b / name).read_bytes()
            assert bytes_a == bytes_b, f"{name} differs between two identical runs"
    finally:
        shutil.rmtree(SCRATCH, ignore_errors=True)


def test_axes_are_labelled_in_timesteps_not_windows():
    """The evaluation unit is the timestep, not the window
    — the composite figure's x-axis
    must say so, and the stale "Window Index" label must not survive anywhere."""
    src = (ROOT / "tsad" / "reporting" / "figures.py").read_text(encoding="utf-8")
    assert 'set_xlabel("Time step' in src
    assert "Window Index" not in src


def _suite(scenario="S2+M2N2", with_dims=False, trace=False):
    score_train, score_test, label, prediction = _synthetic()
    dim_score = np.abs(np.random.default_rng(1).normal(size=(len(score_test), 4))) if with_dims else None
    return run_visual_suite(
        score_test, label, prediction, threshold=2.0,
        meta={"model": "MLP", "machine": "1-1", "scenario": scenario, "threshold_name": "q99"},
        anomaly_score_val=score_train, dim_score=dim_score,
        threshold_trace=np.full(len(score_test), 2.0) if trace else None,
    )


def test_scenario_names_for_the_four_scenario_kinds():
    # The label strings the cells produce (experiments/cells/streaming.py, s1_offline.py,
    # s3_threshold.py); artifacts pass them lower-cased, so case must not matter.
    assert scenario_name("S1") == "Baseline"
    assert scenario_name("S2+M2N2") == "TTA (M2N2)"
    assert scenario_name("s2+candi") == "TTA (CANDI)"
    assert scenario_name("S3+DYN_RDSPOT") == "Dynamic Threshold (R-DSPOT)"
    assert scenario_name("s3+dyn_dspot") == "Dynamic Threshold (DSPOT)"
    assert scenario_name("S4-GATE+DYN_RDSPOT+M2N2") == "TTA (M2N2) + Dynamic Threshold (R-DSPOT)"
    assert scenario_name("s4-gate+dyn_dspot+candi") == "TTA (CANDI) + Dynamic Threshold (DSPOT)"


def test_timeline_title_is_the_header_and_the_counts_only():
    fig = _suite("S2+M2N2")["score_timeline"]
    ax = fig.axes[0]
    assert fig._suptitle.get_text() == "Timeline Skor Anomali", fig._suptitle.get_text()
    detail, result = [t.get_text() for t in fig.texts if t is not fig._suptitle]
    assert detail == "MLP | Mesin 1-1 | M2N2 | q99", detail
    assert result.startswith("Alarm rate ") and " | Precision " in result and " | F1 " in result and " | Composite F-score " in result, result
    assert "TP" not in result
    text = " ".join([ax.get_title(loc="left"), *(t.get_text() for t in ax.texts),
                     *(t.get_text() for t in fig.texts)])
    for gone in ("Threshold:", "window", "seed", "Reading the chart", "above the axis"):
        assert gone not in text, gone
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "Threshold" not in legend and "q99" in legend, legend
    plt.close(fig)


def test_timeline_legend_sits_below_the_axes_and_inside_the_figure():
    fig = _suite()["score_timeline"]
    fig.canvas.draw()
    ax = fig.axes[0]
    box, area, page = ax.get_legend().get_window_extent(), ax.get_window_extent(), fig.bbox
    assert box.y1 <= area.y0 + 1, "the legend must not cover the plot"
    assert box.y0 >= page.y0 - 1 and box.x0 >= page.x0 - 1 and box.x1 <= page.x1 + 1, (box, page)
    plt.close(fig)


def test_timeline_is_page_sized_so_its_text_stays_readable():
    """A figure drawn at 16 x 7 inches shrinks to about a third of its text size on a page; at
    this size a 10 pt label is still about 8 pt in a one-column thesis figure."""
    fig = _suite()["score_timeline"]
    width, height = fig.get_size_inches()
    assert width <= 11 and width / height <= 2.2, (width, height)
    assert fig.axes[0].xaxis.label.get_fontsize() >= 10
    plt.close(fig)


def test_saved_figures_have_no_empty_margin_on_the_right():
    for name, fig in _suite(with_dims=True).items():
        path = SCRATCH / f"{name}_margin.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fig.savefig(path)
            img = plt.imread(path)[..., :3]
            cols = np.where((img < 0.97).any(axis=(0, 2)))[0]
            gap = img.shape[1] - 1 - cols.max()
            assert gap <= 0.02 * img.shape[1], f"{name}: {gap}px empty on the right"
            assert cols.min() <= 0.02 * img.shape[1], f"{name}: empty on the left"
        finally:
            plt.close(fig)
            shutil.rmtree(SCRATCH, ignore_errors=True)


def test_ranking_curves_are_plain_threshold_free_curves():
    fig = _suite("S3+DYN_RDSPOT", trace=True)["plot_ranking_curves"]
    assert fig._suptitle.get_text() == "Kurva Precision-Recall dan ROC"
    ax_pr, ax_roc = fig.axes
    assert ax_pr.get_title() == "Area Under the Precision-Recall Curve (AUPRC)"
    assert ax_roc.get_title() == "Area Under the ROC Curve (AUROC)"
    assert (ax_pr.get_xlabel(), ax_pr.get_ylabel()) == ("Recall", "Precision")
    assert (ax_roc.get_xlabel(), ax_roc.get_ylabel()) == ("False positive rate", "True positive rate")
    assert [t.get_text() for t in fig.texts] == ["Kurva Precision-Recall dan ROC", "MLP | Mesin 1-1 | R-DSPOT"]
    for ax in (ax_pr, ax_roc):
        assert not ax.collections, "a threshold marker (scatter) is on a threshold-free curve"
    pr = [t.get_text() for t in ax_pr.get_legend().get_texts()]
    roc = [t.get_text() for t in ax_roc.get_legend().get_texts()]
    assert len(pr) == 1 and pr[0].startswith("AUPRC = "), pr
    assert len(roc) == 2 and roc[0].startswith("AUROC = ") and roc[1] == "Chance", roc
    plt.close(fig)


def test_feature_importance_is_a_two_by_two_grid_of_the_four_decision_groups():
    fig = _suite("S2+M2N2", with_dims=True)["plot_feature_importance"]
    assert len(fig.axes) == 4
    titles = [ax.get_title().split(",")[0] for ax in fig.axes]
    assert titles == ["True Positive", "False Positive", "False Negative", "True Negative"], titles
    width, height = fig.get_size_inches()
    assert width <= 10 and width / height <= 1.6, (width, height)
    plt.close(fig)


def test_every_text_in_the_ranking_and_feature_figures_is_at_least_10_pt_on_a_page_sized_figure():
    """The text shrinks with the figure on a page, so a figure drawn wide with small text is
    unreadable in a paper: at most 11 inches wide, nothing under 10 pt."""
    figures = _suite("S2+M2N2", with_dims=True)
    for name in ("plot_ranking_curves", "plot_feature_importance"):
        fig = figures[name]
        assert fig.get_size_inches()[0] <= 11, (name, fig.get_size_inches())
        texts = [t for ax in fig.axes for t in (ax.title, ax.xaxis.label, ax.yaxis.label,
                                                *ax.get_xticklabels(), *ax.get_yticklabels())]
        texts += [t for ax in fig.axes if ax.get_legend() for t in ax.get_legend().get_texts()]
        texts += list(fig.texts)
        small = {t.get_text(): t.get_fontsize() for t in texts if t.get_text() and t.get_fontsize() < 10}
        assert not small, (name, small)
    plt.close("all")


def test_feature_importance_title_is_the_header_only():
    fig = _suite("S4-GATE+DYN_RDSPOT+CANDI", with_dims=True)["plot_feature_importance"]
    assert fig._suptitle.get_text() == "Feature Importance"
    assert fig.texts[-1].get_text() == "MLP | Mesin 1-1 | CANDI | R-DSPOT"
    plt.close(fig)


def test_threshold_scores_composite_is_precision_with_point_adjusted_recall():
    label = np.array([0, 1, 1, 1, 1, 0, 0, 1, 1, 0])
    pred = np.array([0, 1, 0, 0, 0, 1, 0, 0, 0, 0])   # one hit in the first segment, one false alarm
    f1, comp = threshold_scores(label, pred)
    # precision 1/2, raw recall 1/6, adjusted recall 4/6 (the whole first segment counts)
    assert abs(f1 - 2 * 0.5 * (1 / 6) / (0.5 + 1 / 6)) < 1e-9
    assert abs(comp - 2 * 0.5 * (4 / 6) / (0.5 + 4 / 6)) < 1e-9
    assert threshold_scores(label, np.zeros(10)) == (0.0, 0.0)


def test_s1_run_title_names_the_threshold_not_baseline():
    meta = {"machine": "1-1", "model": "MLP", "scenario": "S1"}
    assert run_title({**meta, "threshold_name": "pot"}) == "MLP | Mesin 1-1 | POT"
    assert run_title({**meta, "threshold_name": "best_f1"}) == "MLP | Mesin 1-1 | Oracle F1-C"
    assert run_title({**meta, "threshold_name": "oracle_f1"}) == "MLP | Mesin 1-1 | Oracle F1"
    assert run_title({**meta, "scenario": "S2+M2N2", "threshold_name": "q95"}) == "MLP | Mesin 1-1 | M2N2 | q95"


def main() -> int:
    failures = []
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_"):
            continue
        print(f"{name}:")
        try:
            fn()
            print("  PASS")
        except Exception as exc:
            failures.append(f"{name}: {exc}")
            print(f"  FAIL: {type(exc).__name__}: {exc}")
    if failures:
        print(f"\n{len(failures)} failing")
        return 1
    print("\nall reporting figure checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
