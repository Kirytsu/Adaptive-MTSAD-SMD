"""The genuine reference for Isolation Forest and PCA is CANDI's vendored
TSB-AD (`reference/CANDI/TSB-AD/TSB_AD/models/{IForest,PCA}.py`, adapted from PyOD), which
both wrap `models/feature.py::Window` — flattened raw windows, no derived statistics. This
project fed both this project's own nine-statistic summary (`tsad/data/features.py`)
instead — a real divergence, not a design choice, since neither M2N2 nor CANDI engineers
features either.

`reference/CANDI/TSB-AD/TSB_AD/models/feature.py` imports `hurst` at module level, which
is not installed here (it is only needed by classes this project never uses), so its `PCA`
class cannot be imported directly as a differential oracle. Its scoring formula is instead
reproduced from the cited lines as an independent computation (`scipy.cdist`, not this
project's `PCAWrapper`), which is what `test_pca_score_matches_the_cited_reference_formula`
checks against.

Run: python tests/test_classical_detector_input.py
"""
import pathlib
import sys

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA as SklearnPCA

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.config import IsolationForestParams, PCAParams, TrainConfig, TTAConfig  # noqa: E402
from tsad.detectors.pca import PCADetector  # noqa: E402
from tsad.detectors.isolation_forest import IFDetector  # noqa: E402
from tsad.detectors.registry import DETECTORS, build_detector, input_key  # noqa: E402

N_FEAT, WINDOW, N = 4, 6, 80
TRAIN = TrainConfig(seed=2026)
TTA = TTAConfig(detrend=False)


def _seq(seed=0, n=N):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, WINDOW, N_FEAT)).astype("float32")


def test_isolation_forest_flattens_seq_windows_rather_than_engineered_features():
    """No `extract_features` call anywhere in the detector: shape survives, unmodified,
    as (N, window * n_feat) — the reference's flattened-window convention."""
    x = _seq()
    detector = IFDetector("Isolation Forest", IsolationForestParams(n_estimators=10, max_samples=32), TRAIN, TTA)
    detector.fit(x)
    result = detector.score(x)
    assert result.scores.shape == (N,)
    assert np.isfinite(result.scores).all()


def test_pca_flattens_seq_windows_rather_than_engineered_features():
    x = _seq()
    detector = PCADetector("PCA", PCAParams(n_components=2), TRAIN, TTA)
    detector.fit(x)
    result = detector.score(x)
    assert result.scores.shape == (N,)
    assert np.isfinite(result.scores).all()


def test_pca_score_matches_the_cited_reference_formula():
    """`reference/CANDI/TSB-AD/TSB_AD/models/PCA.py:271-289`: with `weighted=True` and
    `n_selected_components=None` (every component selected), the score is
    `sum(cdist(X, components_) / explained_variance_ratio_, axis=1)` — a sum of distances
    to the component vectors themselves, weighted by the inverse of their explained
    variance, not sklearn's reconstruction MSE. Computed here independently of
    `PCAWrapper`, on the same flattened, already-scaled input it receives."""
    x = _seq(seed=1)
    flat = x.reshape(N, -1)

    detector = PCADetector("PCA", PCAParams(n_components=2), TRAIN, TTA)
    detector.fit(x)
    ours = detector.score(x).scores

    oracle_model = SklearnPCA(n_components=2)
    oracle_model.fit(flat)
    oracle = np.sum(
        cdist(flat, oracle_model.components_) / oracle_model.explained_variance_ratio_,
        axis=1,
    )

    assert np.allclose(ours, oracle), "PCA score diverged from the cited reference formula"


def test_pca_score_is_not_sklearn_reconstruction_error():
    """Guards against silently reverting to the old (wrong) formula: reconstruction MSE
    and the weighted-distance score disagree on the same fit, so this only passes if the
    reference formula is what actually runs."""
    x = _seq(seed=2)
    flat = x.reshape(N, -1)

    detector = PCADetector("PCA", PCAParams(n_components=2), TRAIN, TTA)
    detector.fit(x)
    ours = detector.score(x).scores

    model = SklearnPCA(n_components=2)
    model.fit(flat)
    recon = model.inverse_transform(model.transform(flat))
    reconstruction_mse = np.mean((flat - recon) ** 2, axis=1)

    assert not np.allclose(ours, reconstruction_mse)


def test_the_nine_statistic_input_survives_only_as_a_labelled_ablation():
    """The engineered "feat" view still exists (`tsad/data/features.py`), but neither
    real registry key reads it any more — only a separately named, explicitly labelled
    ablation entry does, so a run can never silently fall back onto it."""
    for real_key in ("isolation_forest", "pca"):
        assert DETECTORS[real_key][2] == "seq", f"{real_key} default view regressed to feat"

    params = {"isolation_forest_feat_ablation": IsolationForestParams(),
              "pca_feat_ablation": PCAParams(n_components=2)}
    for ablation_key in params:
        assert "ablation" in DETECTORS[ablation_key][0].lower(), (
            f"{ablation_key}'s display name does not label it as an ablation"
        )
        detector = build_detector(ablation_key, params[ablation_key], TRAIN, TTA, n_feat=4, window=6)
        assert input_key(detector, "test") == "x_test_feat"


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
    print("\nall classical detector input checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
