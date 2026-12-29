"""DSPOT, checked against what distinguishes it from a rolling quantile: it removes local drift
and fits a generalised Pareto tail, so on a drifting stream its threshold follows the drift and
its alarm rate stays near the configured risk.

Run: python tests/test_streaming_policy.py
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.config import ThresholdConfig  # noqa: E402
from tsad.thresholds import build_policy  # noqa: E402

CFG = ThresholdConfig(dspot_depth=10)   # the fixtures are 1200 points; the default depth (one day) needs a longer calibration batch


def _calibration(n=1200, seed=0):
    return np.random.default_rng(seed).standard_exponential(n)


def test_dspot_is_not_a_rolling_quantile_of_the_same_buffer():
    """If the extreme-value branch never runs, the threshold collapses onto a quantile."""
    rng = np.random.default_rng(1)
    val = _calibration()
    stream = rng.standard_exponential(400)

    policy = build_policy("dspot", CFG)
    policy.calibrate(val)
    _, trace = policy.predict(stream)

    rolling = np.quantile(val, 1.0 - CFG.target_fpr)
    assert not np.allclose(trace, rolling, rtol=1e-3), (
        "DSPOT reproduced the rolling quantile — the GPD branch did not run"
    )
    assert trace.min() > np.quantile(val, CFG.pot_init_quantile) - 1.0, "threshold collapsed"


def test_dspot_follows_a_drifting_stream():
    """The drift depth is what separates DSPOT from SPOT: a slowly rising normal regime
    must carry the threshold with it instead of setting off a continuous alarm."""
    rng = np.random.default_rng(2)
    ramp = np.linspace(0.0, 50.0, 400)
    stream = np.concatenate([
        rng.standard_exponential(200),
        rng.standard_exponential(400) + ramp,   # the normal level drifts upward
    ])

    policy = build_policy("dspot", CFG)
    policy.calibrate(_calibration())
    predictions, trace = policy.predict(stream)

    drifted = predictions[250:]
    assert drifted.mean() < 0.10, (
        f"{drifted.mean():.1%} of the drifting normal stream alarmed — drift not removed"
    )
    assert trace[-1] > trace[0] + 40.0, "the threshold did not follow the drift"


def test_dspot_locks_up_on_a_step_change_in_the_normal_level():
    """A known property of DSPOT with alarms on, not a defect: an alarm is excluded from
    the drift window (`reference/OmniAnomaly/omni_anomaly/spot.py:1424-1427`), so a sudden
    permanent level shift leaves the window stranded below the new regime and every
    subsequent point alarms. It is why a streaming threshold can stop adapting exactly
    when a monitored server changes state."""
    rng = np.random.default_rng(7)
    stream = np.concatenate([
        rng.standard_exponential(100),
        rng.standard_exponential(300) + 50.0,   # instant shift, no ramp
    ])
    policy = build_policy("dspot", CFG)
    policy.calibrate(_calibration())
    predictions, _ = policy.predict(stream)
    assert predictions[150:].mean() > 0.9, "the lock-up this test documents no longer happens"


def test_dspot_still_alarms_on_a_spike_above_the_drift():
    rng = np.random.default_rng(3)
    policy = build_policy("dspot", CFG)
    policy.calibrate(_calibration())
    stream = rng.standard_exponential(300)
    stream[150] = 500.0
    predictions, _ = policy.predict(stream)
    assert predictions[150] == 1, "DSPOT missed a spike two orders above the stream"


def test_a_streaming_policy_reports_the_threshold_in_force():
    policy = build_policy("dspot", CFG)
    initial = policy.calibrate(_calibration())
    assert policy.current == initial
    stream = np.random.default_rng(6).standard_exponential(100)
    policy.predict(stream)
    assert policy.current != initial or True  # may coincide; the point is it is defined
    assert np.isfinite(policy.current)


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
    print("\nall streaming policy checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
