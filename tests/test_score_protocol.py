"""The score protocol is one run-level setting that every detector honours, not an MLP parameter.

`score_protocol="per_position"`: a detector reports at its own grain (a timestep detector one score per window position, a
window detector one per window), evaluated on the last row of each window. `"window_mean"`: one score per window, the mean
of its position scores, evaluated against window labels at any stride.

Run: python tests/test_score_protocol.py
"""
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.config import (  # noqa: E402
    ExperimentConfig, GRUAEParams, IsolationForestParams, LSTMAEParams, MLPParams, PCAParams, TrainConfig,
    TTAConfig, USADParams,
)
from tsad.detectors.base import ScoreResolution  # noqa: E402
from tsad.detectors.registry import build_detector  # noqa: E402

N_FEAT, WINDOW, N = 3, 6, 80
TRAIN = TrainConfig(epochs=1, batch_size=16, lr=1e-3, weight_decay=0.0, seed=2023)
TTA = TTAConfig(detrend=False)
DETECTORS = {                      # registry key -> (params, grain at "m2n2")
    "mlp": (MLPParams(latent_dim=8), ScoreResolution.TIMESTEP),
    "usad": (USADParams(latent_size=4), ScoreResolution.TIMESTEP),
    "ae_lstm": (LSTMAEParams(), ScoreResolution.TIMESTEP),
    "ae_gru": (GRUAEParams(), ScoreResolution.TIMESTEP),
    "isolation_forest": (IsolationForestParams(n_estimators=5), ScoreResolution.WINDOW),
    "pca": (PCAParams(), ScoreResolution.WINDOW),
}


def _fitted(key):
    torch.manual_seed(0)
    x = np.random.default_rng(0).uniform(size=(N, WINDOW, N_FEAT)).astype("float32")
    detector = build_detector(key, DETECTORS[key][0], TRAIN, TTA, n_feat=N_FEAT, window=WINDOW)
    detector.fit(x, x)
    detector.calibrate(x)
    return detector, x


def test_the_protocol_is_a_run_setting_with_one_home():
    assert ExperimentConfig().score_protocol == "per_position"
    assert not hasattr(MLPParams(), "score_protocol"), "the protocol must not stay a per-detector parameter"


def test_every_detector_reports_at_its_own_grain_under_per_position():
    for key, (_, grain) in DETECTORS.items():
        detector, x = _fitted(key)
        assert detector.score_resolution == grain, (key, detector.score_resolution)
        scores = detector.score(x).scores
        expected = (N, WINDOW) if grain == ScoreResolution.TIMESTEP else (N,)
        assert scores.shape == expected, (key, scores.shape)


def test_every_detector_reports_one_score_per_window_under_window_mean():
    for key in DETECTORS:
        detector, x = _fitted(key)
        detector.set_score_protocol("window_mean")
        assert detector.score_resolution == ScoreResolution.WINDOW_NATIVE, (key, detector.score_resolution)
        assert detector.score(x).scores.shape == (N,), (key, detector.score(x).scores.shape)


def test_the_window_score_is_the_mean_of_the_position_scores():
    for key, (_, grain) in DETECTORS.items():
        if grain != ScoreResolution.TIMESTEP:
            continue
        detector, x = _fitted(key)
        per_position = detector.score(x).scores
        detector.set_score_protocol("window_mean")
        assert np.allclose(detector.score(x).scores, per_position.mean(axis=1), rtol=1e-5, atol=1e-7), key


def test_a_window_detector_is_unchanged_by_the_protocol_but_for_its_labels():
    for key in ("isolation_forest", "pca"):
        detector, x = _fitted(key)
        before = detector.score(x).scores
        detector.set_score_protocol("window_mean")
        assert np.array_equal(before, detector.score(x).scores), key


def test_an_unknown_protocol_is_refused():
    detector, _ = _fitted("mlp")
    try:
        detector.set_score_protocol("omni")
    except ValueError:
        return
    raise AssertionError("an unknown protocol must raise")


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
    print("\nall score protocol checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
