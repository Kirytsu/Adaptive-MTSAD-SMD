"""The small differences the reference audits left, each either fixed here or recorded in the vault
(`Parameters`): USAD's weight decay reaches its optimizers, a CANDI config cannot ask for a trend
estimate it never had, and PCA's zero-pruning is a no-op for the score.

Run: python tests/test_small_divergences.py
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.adaptation import TTAManager  # noqa: E402
from tsad.config import CandiConfig, PCAParams, TrainConfig, TTAConfig, USADParams  # noqa: E402
from tsad.detectors.registry import build_detector  # noqa: E402

N_FEAT, WINDOW = 3, 6


def test_usads_weight_decay_reaches_both_of_its_optimizers():
    import tsad.detectors.usad as usad_module

    seen = []
    real = usad_module.optim.Adam
    usad_module.optim.Adam = lambda params, **kw: seen.append(kw) or real(params, **kw)
    try:
        train = TrainConfig(epochs=1, batch_size=16, lr=1e-3, weight_decay=0.01, seed=0)
        x = np.random.default_rng(0).normal(size=(32, WINDOW, N_FEAT)).astype("float32")
        build_detector("usad", USADParams(latent_size=4), train, TTAConfig(detrend=False),
                       n_feat=N_FEAT, window=WINDOW).fit(x)
    finally:
        usad_module.optim.Adam = real
    assert [kw["weight_decay"] for kw in seen] == [0.01, 0.01], seen


def test_a_candi_config_that_asks_for_a_trend_estimate_is_refused():
    """CANDI never builds a Detrender, and the stream feeds one whenever it exists."""
    try:
        TTAManager(TTAConfig(method="candi", enabled=True, detrend=True), CandiConfig(), WINDOW, {})
    except ValueError as exc:
        assert "tta.detrend=False" in str(exc), exc
    else:
        raise AssertionError("CANDI with detrend=True was accepted")
    TTAManager(TTAConfig(method="candi", enabled=True, detrend=False), CandiConfig(), WINDOW, {})
    TTAManager(TTAConfig(method="candi", enabled=False, detrend=True), CandiConfig(), WINDOW, {})


def test_constant_columns_do_not_change_the_pca_score():
    """TSB-AD drops all-zero standardized columns before fitting
    (`reference/CANDI/TSB-AD/TSB_AD/models/PCA.py:231-232`); here they stay. A constant column, 0 after the pipeline's standard scaling, has
    no variance, so it adds nothing to the components, their weights or the distances."""
    rng = np.random.default_rng(0)
    base = rng.normal(size=(60, WINDOW, N_FEAT)).astype("float32")
    padded = np.concatenate([base, np.zeros((60, WINDOW, 2), dtype="float32")], axis=2)
    train = TrainConfig(epochs=1, batch_size=16, lr=1e-3, weight_decay=0.0, seed=0)
    scores = []
    for x in (base, padded):
        detector = build_detector("pca", PCAParams(), train, TTAConfig(detrend=False),
                                  n_feat=x.shape[-1], window=WINDOW)
        detector.fit(x)
        scores.append(detector.score(x).scores)
    assert np.allclose(scores[0], scores[1], rtol=1e-4), np.abs(scores[0] - scores[1]).max()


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
    print("\nall small-divergence checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
