"""The contract every detector honours, checked through the registry.

Tests build detectors the way the pipeline does — by name, through the registry — so
they exercise the public interface and stay silent about any detector's internals.

Run: python tests/test_detector_interface.py
"""
import dataclasses
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.config import (  # noqa: E402
    GRUAEParams, IsolationForestParams, LSTMAEParams, MLPParams, PCAParams, TrainConfig,
    TTAConfig, USADParams,
)
from tsad.detectors import ScoreResult  # noqa: E402
from tsad.detectors.registry import DETECTORS, build_detector  # noqa: E402
from experiments.seeding import seed_everything  # noqa: E402

N_FEAT, WINDOW, N = 5, 12, 120

# Small enough to train in seconds; shape is what matters, not accuracy.
TINY = {
    "isolation_forest": IsolationForestParams(n_estimators=10, max_samples=32),
    "pca": PCAParams(n_components=2),
    "mlp": MLPParams(latent_dim=4),
    "ae_lstm": LSTMAEParams(hidden=8, n_layers=1, dropout=0.0),
    "ae_gru": GRUAEParams(hidden=8, n_layers=1, dropout=0.0),
    "usad": USADParams(latent_size=4),
    # Same detectors, wired to the labelled nine-statistic ablation view.
    "isolation_forest_feat_ablation": IsolationForestParams(n_estimators=10, max_samples=32),
    "pca_feat_ablation": PCAParams(n_components=2),
}
TRAIN = TrainConfig(epochs=1, batch_size=32, lr=1e-3, weight_decay=0.0, seed=2026)
TTA = TTAConfig(detrend=False)


def _fit_and_score(key):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(N, WINDOW, N_FEAT)).astype("float32")
    detector = build_detector(key, TINY[key], TRAIN, TTA, n_feat=N_FEAT, window=WINDOW)
    detector.fit(x)
    # The pipeline fits, then calibrates on held-out data, then scores; a detector that
    # needs no calibration ignores the call.
    detector.calibrate(x)
    return detector, detector.score(x)


def test_score_returns_a_score_result():
    for key in DETECTORS:
        _, result = _fit_and_score(key)
        assert isinstance(result, ScoreResult), f"{key}: score() returned {type(result).__name__}"
        assert len(result.scores) == N, f"{key}: expected {N} scores, got {len(result.scores)}"
        assert np.isfinite(result.scores).all(), f"{key}: non-finite scores"
        if result.dim_scores is not None:
            assert len(result.dim_scores) == N, f"{key}: dim scores misaligned"
        print(f"  {key:18} -> ScoreResult(scores={np.shape(result.scores)}, "
              f"dim_scores={np.shape(result.dim_scores) if result.dim_scores is not None else None})")


def test_score_result_unpacks_as_a_pair():
    """Existing callers unpack `scores, dim_scores`; that must keep working."""
    _, result = _fit_and_score("pca")
    scores, dim_scores = result
    assert scores is result.scores and dim_scores is result.dim_scores


def test_every_detector_declares_its_score_direction():
    for key in DETECTORS:
        detector = build_detector(key, TINY[key], TRAIN, TTA, n_feat=N_FEAT, window=WINDOW)
        direction = getattr(detector, "score_direction", None)
        assert direction in ("higher_is_worse", "lower_is_worse"),             f"{key}: score_direction is {direction!r}"
        print(f"  {key:18} -> {direction}")


def test_declared_direction_is_trusted_over_the_distribution():
    """A heavy-tailed train split must not silently invert a detector's polarity.

    These scores satisfy `q99(test) < q50(train)`, which is what the old runtime
    heuristic keyed on. With the direction declared, nothing is flipped.
    """
    from tsad.evaluation import ScoreProcessor

    train = np.concatenate([np.zeros(90), np.full(10, 1000.0)])  # median 0, heavy tail
    test = np.full(50, -5.0)                                     # entirely below it
    assert np.quantile(test, 0.99) < np.median(train)

    out_train, out_test = ScoreProcessor().process(train, test, direction="higher_is_worse")
    assert np.allclose(out_test, test), "declared direction was overridden by a heuristic"
    assert np.allclose(out_train, train)

    flipped_train, flipped_test = ScoreProcessor().process(train, test, direction="lower_is_worse")
    assert np.allclose(flipped_test, -test), "lower_is_worse must invert the scores"


def test_the_registry_says_which_view_a_detector_consumes():
    """Callers ask the registry for the data key; a detector does not carry that flag."""
    from tsad.detectors.registry import input_key

    expected = {
        # TSB-AD's IForest/PCA consume flattened raw windows, not the engineered "feat"
        # summary (`reference/CANDI/TSB-AD/TSB_AD/models/feature.py`, `Window`) — each flattens "seq"
        # internally.
        "isolation_forest": "x_test_seq",
        "pca": "x_test_seq",
        "mlp": "x_test_seq",
        "ae_lstm": "x_test_seq",
        "ae_gru": "x_test_seq",
        "usad": "x_test_seq",
        "isolation_forest_feat_ablation": "x_test_feat",
        "pca_feat_ablation": "x_test_feat",
    }
    for key, want in expected.items():
        detector = build_detector(key, TINY[key], TRAIN, TTA, n_feat=N_FEAT, window=WINDOW)
        got = input_key(detector, "test")
        assert got == want, f"{key}: input_key gave {got!r}, expected {want!r}"
        assert input_key(detector, "train") == want.replace("test", "train")
        print(f"  {key:18} -> {got}")


def test_the_isolation_forest_answers_to_the_configured_seed():
    """A hardcoded random_state made every seed produce the same forest, so a
    three-seed run reported no variance where variance exists."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(N, WINDOW * N_FEAT)).astype("float32")

    def scores(seed):
        detector = build_detector(
            "isolation_forest", TINY["isolation_forest"], dataclasses.replace(TRAIN, seed=seed),
            TTA, n_feat=N_FEAT, window=WINDOW,
        )
        detector.fit(x)
        detector.calibrate(x)
        return detector.score(x).scores

    assert np.allclose(scores(1), scores(1)), "the same seed gave two different forests"
    assert not np.allclose(scores(1), scores(2)), "the seed does not reach the forest"


def test_a_deep_detector_answers_to_the_configured_seed():
    """Weight initialisation and batch shuffling both draw from torch's generator. Unseeded,
    two runs under the same seed trained different models, and a seed was only a label.
    The runner seeds once per experiment (`seed_everything`); the detector does not."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(N, WINDOW, N_FEAT)).astype("float32")

    for key in ("mlp", "usad", "ae_lstm", "ae_gru"):
        def scores(seed):
            seed_everything(seed)
            detector = build_detector(key, TINY[key], dataclasses.replace(TRAIN, seed=seed),
                                      TTA, n_feat=N_FEAT, window=WINDOW)
            detector.fit(x)
            detector.calibrate(x)
            return detector.score(x).scores

        assert np.allclose(scores(1), scores(1)), f"{key}: the same seed trained two models"
        assert not np.allclose(scores(1), scores(2)), f"{key}: the seed does not reach it"


def test_nothing_outside_a_detector_assigns_to_its_score_attributes():
    """`score()` returns a `ScoreResult`, so a run's train/val/test
    scores travel as data (the runner's `scores` dict, cell parameters), not as attributes
    the runner writes onto the detector and cells read back."""
    detector = build_detector("pca", TINY["pca"], TRAIN, TTA, n_feat=N_FEAT, window=WINDOW)
    for attr in ("anomaly_score_train", "anomaly_score_test",
                 "anomaly_score_dim_train", "anomaly_score_dim_test"):
        assert not hasattr(detector, attr), f"{attr} still exists on a fresh detector"
    assert not hasattr(detector, "get_state"), "get_state() should be gone"

    offenders = []
    for path in [ROOT / "experiments" / "runner.py",
                 *(ROOT / "experiments" / "cells").glob("*.py")]:
        text = path.read_text(encoding="utf-8")
        for attr in ("anomaly_score_train", "anomaly_score_test",
                     "anomaly_score_dim_train", "anomaly_score_dim_test", "anomaly_score_val"):
            if f"detector.{attr}" in text or f"exe.{attr}" in text:
                offenders.append(f"{path.relative_to(ROOT)}: {attr}")
    assert not offenders, f"still reading/writing a detector's score attributes: {offenders}"


def test_no_module_reads_use_features():
    """The flag is gone; only the registry knows which view a detector takes."""
    offenders = []
    for root in (ROOT / "tsad", ROOT / "experiments"):
        for path in root.rglob("*.py"):
            if path.name == "registry.py":
                continue
            if "use_features" in path.read_text(encoding="utf-8"):
                offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"still reading use_features: {offenders}"


def test_a_misspelled_param_or_the_wrong_params_class_fails_instead_of_being_ignored():
    try:
        MLPParams(latent_dimm=4)
    except TypeError:
        pass
    else:
        raise AssertionError("a misspelled field was accepted")
    try:
        build_detector("mlp", USADParams(), TRAIN, TTA, n_feat=N_FEAT, window=WINDOW)
    except TypeError:
        pass
    else:
        raise AssertionError("mlp accepted USAD's params")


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
            print(f"  FAIL: {exc}")
    if failures:
        print(f"\n{len(failures)} failing")
        return 1
    print("\nall detector interface checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
