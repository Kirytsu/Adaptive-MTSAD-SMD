"""Differential tests of POT and DSPOT against the reference code itself, loaded unmodified
(`reference/` stays read-only):

- DSPOT against OmniAnomaly's `dSPOT` (`reference/OmniAnomaly/omni_anomaly/spot.py:1039`): the
  bookkeeping end to end (peaks, counts, drift window, alarms), with the one deliberate
  divergence, the GPD fit (SciPy MLE against Grimshaw), removed by giving both the same fit.

Run: python tests/test_dspot_against_reference.py
"""
import importlib.util
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.config import ThresholdConfig  # noqa: E402
from tsad.thresholds.dspot import DspotPolicy  # noqa: E402
from tsad.thresholds.gpd import fit_gpd  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pot_initial_threshold_is_the_references_sorted_index_not_an_interpolated_quantile():
    spot = _load("_reference_spot_pot", ROOT / "reference" / "OmniAnomaly" / "omni_anomaly" / "spot.py")
    from tsad.thresholds.static import PotPolicy
    for n in (1001, 4000, 4730):
        val = np.random.default_rng(n).gamma(2.0, 1.0, n)
        reference = spot.SPOT(q=1e-2)
        reference.fit(val, val[:10])
        reference.initialize(level=0.98, verbose=False)      # the upper-tail form of the same method
        policy = PotPolicy(ThresholdConfig(target_fpr=1e-2, pot_init_quantile=0.98))
        policy.calibrate(val)
        assert policy.init_threshold == reference.init_threshold, (n, policy.init_threshold, reference.init_threshold)


def _grimshaw_as_ours(spot_module):
    """Give the reference dSPOT our GPD fit, so the rest of its bookkeeping can be compared."""
    def grimshaw(self, epsilon=1e-8, n_points=10):
        gamma, sigma = fit_gpd(self.peaks)
        return gamma, sigma, 0.0
    spot_module.dSPOT._grimshaw = grimshaw


def test_dspot_bookkeeping_matches_omnianomaly_dspot_end_to_end():
    spot = _load("_reference_spot_full", ROOT / "reference" / "OmniAnomaly" / "omni_anomaly" / "spot.py")
    _grimshaw_as_ours(spot)

    rng = np.random.default_rng(4)
    t = np.arange(6000)
    series = 1.0 + 0.0004 * t + np.abs(rng.normal(0, 0.3, len(t)))     # a drifting level
    series[3000:3040] += 4.0                                           # a burst of alarms
    series[4500] += 9.0
    init, stream = series[:2000], series[2000:]

    depth, risk = 10, 1e-2
    reference = spot.dSPOT(q=risk, depth=depth)
    reference.fit(init, stream)
    reference.initialize(verbose=False)
    run = reference.run(with_alarm=True)

    cfg = ThresholdConfig(dspot_depth=depth, target_fpr=risk, pot_init_quantile=0.98)
    policy = DspotPolicy(cfg)
    policy.calibrate(init)
    flags, trace = policy.predict(stream)

    assert np.isclose(policy.init_threshold, reference.init_threshold)
    ours_alarms = np.flatnonzero(flags)
    assert len(run["alarms"]) > 0
    assert np.array_equal(ours_alarms, np.array(run["alarms"])), (len(ours_alarms), len(run["alarms"]))
    assert np.isclose(policy.extreme_quantile, reference.extreme_quantile)
    assert policy._n == reference.n and len(policy._peaks) == reference.Nt


def test_our_gpd_fit_recovers_the_truth_where_grimshaw_picks_gamma_zero():
    """The one declared divergence, measured. On a clean GPD sample (shape 0.1, scale 0.8) the
    reference's Grimshaw solver returns gamma = 0, the wrong-sign candidate documented in
    `tsad/thresholds/gpd.py` (`spot.py:290`); SciPy's MLE recovers the generating parameters."""
    spot = _load("_reference_spot_fit", ROOT / "reference" / "OmniAnomaly" / "omni_anomaly" / "spot.py")
    from scipy.stats import genpareto

    peaks = genpareto.rvs(0.1, scale=0.8, size=400, random_state=5)
    gamma, sigma = fit_gpd(peaks)
    assert abs(gamma - 0.1) < 0.1 and abs(sigma - 0.8) < 0.1, (gamma, sigma)

    reference = spot.SPOT(q=1e-3)
    reference.peaks, reference.Nt = peaks, len(peaks)
    gamma_ref, sigma_ref, _ = reference._grimshaw()
    assert gamma_ref == 0, f"the reference no longer returns gamma = 0 here ({gamma_ref}); revisit gpd.fit_gpd's note"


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
    print("\nall POT and DSPOT reference checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
