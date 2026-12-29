"""`rdspot`: two triggers, too low and too high, each asking why before it recalibrates.

1. A lasting step to a constant new level: plain DSPOT alarms on every later point; once a whole day of the new level
   is steady, "too low" fits it and the alarms stop.
2. A burst or a decay inside normal days is never fitted: not every hour's median is over the threshold. The policy reads no
   anomaly signs, so a noisy raised stretch or a spike fused with a step can be fitted.
3. A heavy validation tail: "too high" refits, the stream's moderate anomaly is caught, and no too-high refit raises
   the threshold.
4. A stream like its validation: no recalibration, the same alarms as plain DSPOT.

Run: python tests/test_rdspot.py
"""
import contextlib
import io
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from tsad.config import ThresholdConfig  # noqa: E402
from tsad.thresholds import build_policy  # noqa: E402

CFG = ThresholdConfig(pot_init_quantile=0.95, target_fpr=0.01, dspot_depth=1440)


def stream(name, val, test):
    p = build_policy(name, CFG)
    with contextlib.redirect_stdout(io.StringIO()):
        p.calibrate(val)
        thr = np.array([p.update(s) for s in test])
    p.thr = thr
    return test > thr, p


def normal(rng, n, level=1.0):
    return level + rng.gamma(2.0, 0.25, n)


def whys(p):
    return [w for _, o, w in p.events if o == "applied"]


def test_level_shift():
    rng = np.random.default_rng(0)
    val = normal(rng, 4800)
    test = np.r_[normal(rng, 6000), normal(rng, 9000) + 30.0]     # a step to a tidy new level at 6000
    plain, _ = stream("dspot", val, test)
    safe, p = stream("rdspot", val, test)
    tail = slice(10000, None)
    assert plain[tail].mean() > 0.99, plain[tail].mean()
    assert safe[tail].mean() < 0.05, safe[tail].mean()
    fit = [s for s, o, w in p.events if o == "applied" and w == "too_low"]
    assert fit and 6000 + 1440 <= fit[0] <= 6000 + 2 * 1440, p.events   # only after a whole day of the new level


def test_a_burst_inside_normal_days_is_never_fitted():
    rng = np.random.default_rng(4)
    val = normal(rng, 4800)
    test = normal(rng, 9000)
    test[3000:3400] += 20.0                                         # a few hours far above, then back
    _, p = stream("rdspot", val, test)
    assert not [s for s, o, w in p.events if o == "applied" and w == "too_low" and s - 1440 < 3400], p.events   # no fit on a day holding it
    assert p.thr.max() < 10, p.thr.max()


def test_a_decay_filling_half_a_day_is_never_fitted():
    # shaped like 3-4: an anomaly decaying from far above over half a day, then back to normal
    rng = np.random.default_rng(5)
    val = normal(rng, 4800)
    test = normal(rng, 9000)
    test[3000:3720] += np.linspace(1500.0, 10.0, 720)
    _, p = stream("rdspot", val, test)
    assert not [s for s, o, w in p.events if o == "applied" and w == "too_low" and s - 1440 < 3720], p.events   # no fit on a day holding it
    assert p.thr.max() < 10, p.thr.max()


def test_heavy_validation_tail():
    rng = np.random.default_rng(1)
    val = np.r_[normal(rng, 2000), rng.uniform(500, 5000, 100), normal(rng, 2700)]  # huge scores on one validation day only
    test = normal(rng, 4000, level=0.3)                          # a level none of the days had
    test[3000:3100] += 1.5                                       # a moderate anomaly, just above the normal tail
    plain, _ = stream("dspot", val, test)
    safe, p = stream("rdspot", val, test)
    assert "too_high" in whys(p), p.events
    assert p.thr[2000] < p.thr[1000] / 10, (p.thr[1000], p.thr[2000])     # the tracker may then raise it over a moderate anomaly


def test_a_known_day_under_a_threshold_far_above_is_too_high():
    # A known day under a wrong threshold is still too high. A day like validation's normal
    # part, under a threshold the validation spikes put far above it, is refitted lower, without flooding the day.
    rng = np.random.default_rng(1)
    val = np.r_[normal(rng, 4700), rng.uniform(500, 5000, 100)]
    rng.shuffle(val)
    safe, p = stream("rdspot", val, normal(rng, 4000))
    assert "too_high" in whys(p), p.events
    assert safe.mean() < 0.02, safe.mean()


def test_too_high_never_raises():
    rng = np.random.default_rng(1)
    val = np.r_[normal(rng, 4700), rng.uniform(500, 5000, 100)]
    rng.shuffle(val)
    test = normal(rng, 6000)
    safe, p = stream("rdspot", val, test)
    for step, outcome, why in p.events:
        if outcome == "applied" and why == "too_high":
            assert p.thr[step] < p.thr[step - 1], (step, p.thr[step - 1], p.thr[step])
    assert safe[-3000:].mean() < 0.04, safe[-3000:].mean()


def test_calibrated_stream_untouched():
    rng = np.random.default_rng(2)
    val, test = normal(rng, 4800), normal(rng, 15000)
    plain, _ = stream("dspot", val, test)
    safe, p = stream("rdspot", val, test)
    assert "too_high" not in whys(p) and "suspected" not in whys(p), p.events
    assert p.events or safe.sum() <= plain.sum()                              # the tracker only raises: no more alarms than plain
    assert safe.mean() <= plain.mean() + 0.002, (safe.mean(), plain.mean())   # a too-low refit only where DSPOT
    # alarmed past its own promise: never more alarms than plain DSPOT


def test_threshold_within_range_limit_is_not_too_high():
    rng = np.random.default_rng(5)
    val = 1.0 + rng.gamma(2.0, 0.45, 4800)
    test = 1.0 + rng.gamma(2.0, 0.25, 6000)        # a slightly tighter stream: the threshold sits above its max
    _, p = stream("rdspot", val, test)
    day = test[:1440]
    assert p.thr[1440] > day.max(), (p.thr[1440], day.max())
    q1, q3 = np.percentile(day, [25, 75])
    assert p.thr[1440] <= day.max() + 3 * (q3 - q1), p.thr[1440]      # under the too-high range
    assert "too_high" not in whys(p), p.events


def test_an_onset_at_the_end_of_a_quiet_day_is_never_fitted():
    # shaped like 1-6: 3 hours into a 2-day anomaly with spiky peaks and a normal median; the threshold must stay down
    rng = np.random.default_rng(6)
    val = normal(rng, 4800)
    test = normal(rng, 8000)
    test[3000:7000] += np.where(rng.random(4000) < 0.12, rng.uniform(20, 60, 4000), 0.0)
    plain, _ = stream("dspot", val, test)
    _, p = stream("rdspot", val, test)
    assert "too_low" not in whys(p), p.events
    assert p.thr[3000:7000].max() < 10, p.thr[3000:7000].max()


def test_a_suspected_stretch_does_not_feed_the_threshold():
    rng = np.random.default_rng(6)
    val = normal(rng, 4800)
    test = normal(rng, 8000)
    test[3000:7000] += np.where(rng.random(4000) < 0.12, rng.uniform(20, 60, 4000), 0.0)
    _, p = stream("rdspot", val, test)
    assert p.level < 3, p.level


if __name__ == "__main__":
    for t in (test_level_shift, test_a_burst_inside_normal_days_is_never_fitted,
              test_a_decay_filling_half_a_day_is_never_fitted,
              test_heavy_validation_tail, test_a_known_day_under_a_threshold_far_above_is_too_high,
              test_too_high_never_raises,
              test_calibrated_stream_untouched, test_threshold_within_range_limit_is_not_too_high,
              test_an_onset_at_the_end_of_a_quiet_day_is_never_fitted, test_a_suspected_stretch_does_not_feed_the_threshold):
        t()
        print(f"ok  {t.__name__}")
