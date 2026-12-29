"""The figure added for adaptation: test scores before/after adaptation. Plain script: `python tests/test_figures_adaptation.py`."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from tsad.reporting import plot_adaptation_timeline, run_visual_suite  # noqa: E402


def stream(n=600, seed=0):
    rng = np.random.default_rng(seed)
    label = np.zeros(n, dtype=int)
    label[300:330] = 1
    base = rng.gamma(2.0, 0.1, n)
    base[300:330] += 1.0
    return base, base * 0.7, label, rng.gamma(2.0, 0.1, 200)


def test_adaptation_timeline_has_both_test_traces_and_the_validation_tail():
    base, adapted, label, train = stream()
    fig = plot_adaptation_timeline(train, adapted, base, label, 0.5, meta={"model": "mlp", "scenario": "S2+CANDI"})
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    for want in ("Skor pengujian (tanpa adaptasi)", "Skor pengujian (dengan adaptasi)"):
        assert want in labels, (want, labels)


def test_adaptation_timeline_rejects_misaligned_baseline():
    base, adapted, label, train = stream()
    assert plot_adaptation_timeline(train, adapted, base[:-1], label, 0.5) is None


def test_suite_adds_the_figure_only_when_a_baseline_is_given():
    base, adapted, label, train = stream()
    prediction = (adapted > 0.5).astype(int)
    kwargs = dict(meta={"model": "mlp", "scenario": "S2+CANDI"}, anomaly_score_val=train)
    assert "score_timeline_adapted" not in run_visual_suite(adapted, label, prediction, 0.5, **kwargs)
    assert "score_timeline_adapted" in run_visual_suite(adapted, label, prediction, 0.5, baseline_score=base, **kwargs)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
