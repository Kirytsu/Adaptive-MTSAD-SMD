"""`peak_fence`: Tukey's far-out fence of the recent hourly peaks. A spike cannot move it, a quiet day cannot pull it
down, a lasting shift enters it.

Run: python tests/test_peak_fence.py
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from tsad.config import ThresholdConfig  # noqa: E402
from tsad.thresholds import build_policy  # noqa: E402

CFG = ThresholdConfig(dspot_depth=1440, rdspot_hour=60)


def run(val, test):
    p = build_policy("peak_fence", CFG)
    p.calibrate(val)
    return p.predict(test)


def test_a_spike_is_caught_and_does_not_move_the_fence():
    rng = np.random.default_rng(0)
    val, test = rng.gamma(2.0, 0.25, 4800), rng.gamma(2.0, 0.25, 4800)
    test[2000:2010] += 500.0
    pred, thr = run(val, test)
    assert pred[2000:2010].all()
    assert thr[-1] < 2 * thr[0], (thr[0], thr[-1])


def test_a_quiet_day_does_not_pull_it_down():
    rng = np.random.default_rng(1)
    val, test = rng.gamma(2.0, 0.25, 4800), rng.gamma(2.0, 0.25, 1440) * 0.05
    _, thr = run(val, test)
    assert thr[-1] > 0.7 * thr[0], (thr[0], thr[-1])


def test_a_lasting_shift_enters_the_memory():
    rng = np.random.default_rng(2)
    val, test = rng.gamma(2.0, 0.25, 4800), 30.0 + rng.gamma(2.0, 0.25, 14400)
    pred, _ = run(val, test)
    assert pred[:100].all() and pred[-1440:].mean() < 0.05, pred[-1440:].mean()


if __name__ == "__main__":
    for t in (test_a_spike_is_caught_and_does_not_move_the_fence, test_a_quiet_day_does_not_pull_it_down,
              test_a_lasting_shift_enters_the_memory):
        t()
        print(f"ok  {t.__name__}")
