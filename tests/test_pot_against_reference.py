"""Differential test: our GPD-tail formulas against OmniAnomaly's own `spot.py`, loaded
unmodified (`reference/` stays read-only). This does not re-run the whole POT/DSPOT
calibration, since our GPD fit is SciPy's numerical MLE and the reference's is Grimshaw's
solver (documented divergence, `tsad/thresholds/dspot.py:24-30`) — feeding both estimators
the same peaks would not generally agree. What must agree, and is exact given the same
`(gamma, sigma)`, is the two deterministic formulas both fits feed into: `_quantile`'s risk
scaling (`spot.py:373-391`) and `backMean`'s moving average (`spot.py:1029-1036`).

Run: python tests/test_pot_against_reference.py
"""
import importlib.util
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.thresholds.gpd import back_mean, gpd_quantile  # noqa: E402


def _reference_spot_module():
    path = ROOT / "reference" / "OmniAnomaly" / "omni_anomaly" / "spot.py"
    spec = importlib.util.spec_from_file_location("_reference_spot", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SPOT_MODULE = _reference_spot_module()


def test_gpd_quantile_matches_spots_own_quantile_formula():
    """Same risk-scaled GPD quantile, fed the same (gamma, sigma, n, Nt, t)."""
    reference = SPOT_MODULE.SPOT(q=1e-3)
    reference.n, reference.Nt, reference.init_threshold = 5000, 42, 1.7

    for gamma, sigma in ((0.3, 0.9), (-0.2, 1.4), (0.0, 1.1)):
        ours = gpd_quantile(reference.init_threshold, gamma, sigma,
                            n=reference.n, n_peaks=reference.Nt, risk=reference.proba)
        theirs = reference._quantile(gamma, sigma)
        assert np.isclose(ours, theirs), (gamma, sigma, ours, theirs)


def test_back_mean_matches_spots_own_backmean():
    """Same moving average, run on the same series."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    for d in (10, 25, 100):
        ours = back_mean(x, d)
        theirs = SPOT_MODULE.backMean(x, d)
        assert ours.shape == theirs.shape, (d, ours.shape, theirs.shape)
        assert np.allclose(ours, theirs), (d, np.max(np.abs(ours - theirs)))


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
    print("\nall POT/DSPOT-vs-reference checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
