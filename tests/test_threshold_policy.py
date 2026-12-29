"""A threshold is an object: it knows where it starts, and whether it moves.

The tests speak only through `build_policy`, the way the pipeline reaches a policy,
and assert the property each policy promises rather than recomputing its formula.

Run: python tests/test_threshold_policy.py
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.config import ThresholdConfig  # noqa: E402
from tsad.thresholds import build_policy  # noqa: E402

CFG = ThresholdConfig()


def test_the_quantile_policy_admits_at_most_the_target_fpr_on_its_calibration_split():
    """q99 exists to let cfg.target_fpr of calibration scores through, and no more."""
    val = np.arange(100, dtype=float)
    policy = build_policy("q99", CFG)
    policy.calibrate(val)
    rate = float(np.mean(val > policy.current))
    assert rate <= CFG.target_fpr, f"{rate:.2%} of calibration scores exceed the threshold"


def test_a_static_policy_does_not_move():
    val = np.arange(100, dtype=float)
    policy = build_policy("q99", CFG)
    initial = policy.calibrate(val)
    assert policy.initial == initial == policy.current
    for score in (0.0, 1e6, -5.0):
        policy.update(score)
    assert policy.current == initial, "a static policy changed during the stream"


def test_pot_extrapolates_past_its_initial_threshold():
    """POT's risk (1%) is stricter than its initial quantile (98%), so the fitted
    threshold must sit above the empirical 98th percentile, not on it."""
    rng = np.random.default_rng(0)
    val = rng.standard_exponential(5000)
    policy = build_policy("pot", CFG)
    policy.calibrate(val)
    t = float(np.quantile(val, policy.init_quantile))
    assert np.isfinite(policy.current)
    assert policy.current > t, f"POT threshold {policy.current:.3f} did not exceed t={t:.3f}"
    assert policy.risk == CFG.target_fpr


def test_the_oracle_finds_a_separating_threshold():
    """Scores are separable at any cut in (0, 9]; the oracle must find one."""
    test_scores = np.array([0.0, 0.0, 0.0, 9.0, 9.0])
    test_labels = np.array([0, 0, 0, 1, 1], dtype=np.int32)
    policy = build_policy("best_f1", CFG)
    policy.calibrate(np.zeros(10), test_scores=test_scores, test_labels=test_labels)
    assert 0.0 < policy.current <= 9.0, f"oracle chose {policy.current}"
    predictions, _ = policy.predict(test_scores)
    assert np.array_equal(predictions, test_labels)


def test_the_oracle_maximises_raw_f1_as_candi_does():
    """Overlapping scores, so the best raw-F1 cut is not the best point-adjusted one; the
    oracle must match CANDI's rule (`reference/CANDI/threshold.py:34-38`) exactly."""
    from sklearn.metrics import precision_recall_curve

    rng = np.random.default_rng(0)
    labels = (rng.random(500) < 0.1).astype(np.int32)
    scores = rng.normal(size=500) + 1.5 * labels
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    expected = thresholds[np.argmax(2 * precision * recall / (precision + recall + 1e-12))]
    policy = build_policy("best_f1", CFG)
    policy.calibrate(np.zeros(10), test_scores=scores, test_labels=labels)
    assert policy.current == expected, f"oracle chose {policy.current}, CANDI would pick {expected}"


def test_the_oracle_refuses_to_calibrate_without_labels():
    policy = build_policy("best_f1", CFG)
    try:
        policy.calibrate(np.zeros(10))
    except ValueError:
        return
    raise AssertionError("the oracle calibrated without labels")


def test_an_explicit_quantile_name_carries_its_own_level():
    """"qNN" defines the quantile itself, so one run holds q95 and q99 beside POT; POT and the generic "quantile" stay on `cfg.target_fpr`."""
    cfg = ThresholdConfig(target_fpr=0.01)
    val = np.arange(1000, dtype=float)
    q95, q99, generic = build_policy("q95", cfg), build_policy("q99", cfg), build_policy("quantile", cfg)
    assert (q95.name, q99.name, generic.name) == ("q95", "q99", "q99")
    assert q95.target_fpr == 0.05 and generic.target_fpr == 0.01
    assert q95.calibrate(val) < q99.calibrate(val) == generic.calibrate(val)
    assert build_policy("pot", cfg).risk == 0.01


def test_the_quantile_name_is_derived_from_target_fpr_in_one_place():
    from tsad.thresholds.registry import is_quantile_name, quantile_name
    assert quantile_name(0.01) == "q99" and quantile_name(0.005) == "q99.5"
    assert is_quantile_name("q99.5") and not is_quantile_name("pot")
    for fpr in (0.01, 0.005, 0.0025):
        build_policy(quantile_name(fpr), ThresholdConfig(target_fpr=fpr))


def test_an_unrecognised_policy_name_raises():
    for name in ("ewma", "", "rolling_quantile", "q"):
        try:
            build_policy(name, CFG)
        except ValueError:
            continue
        raise AssertionError(f"{name!r} was silently accepted")


def test_predict_returns_one_threshold_per_score():
    val = np.arange(100, dtype=float)
    policy = build_policy("q99", CFG)
    policy.calibrate(val)
    scores = np.array([1.0, 200.0, 3.0])
    predictions, trace = policy.predict(scores)
    assert len(trace) == len(scores)
    assert np.array_equal(predictions, (scores >= policy.current).astype(np.int32))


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
    print("\nall threshold policy checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
