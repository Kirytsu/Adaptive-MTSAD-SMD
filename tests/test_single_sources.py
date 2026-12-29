"""One source each for NaN capping, the false-alarm quantile, the "quantile" policy name
and the confusion masks: the pieces that used to be written two to four times.

Run: python tests/test_single_sources.py
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.config import ThresholdConfig  # noqa: E402
from tsad.evaluation import cap_scores, confusion_counts, confusion_masks  # noqa: E402
from tsad.thresholds import build_policy  # noqa: E402
from tsad.thresholds.base import quantile_threshold  # noqa: E402


def test_cap_scores_maps_nan_and_infinities_and_leaves_finite_scores_alone():
    capped = cap_scores(np.array([1.0, np.nan, np.inf, -np.inf], dtype=np.float32))
    assert capped.tolist() == [1.0, 0.0, 1e6, 0.0] and capped.dtype == np.float32
    finite = np.array([0.5, 2.0])
    assert cap_scores(finite).tolist() == finite.tolist()


def test_quantile_threshold_is_the_one_target_fpr_quantile():
    scores = np.random.default_rng(0).normal(size=1000)
    assert quantile_threshold(scores, 0.01) == np.quantile(scores, 0.99, method="higher")
    assert build_policy("quantile", ThresholdConfig()).calibrate(scores) == quantile_threshold(scores, 0.01)


def test_the_quantile_policy_names_itself_from_target_fpr():
    assert build_policy("quantile", ThresholdConfig(target_fpr=0.01)).name == "q99"
    assert build_policy("quantile", ThresholdConfig(target_fpr=0.005)).name == "q99.5"
    assert build_policy("q99", ThresholdConfig()).name == "q99"


def test_confusion_counts_are_the_sums_of_the_masks():
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([1, 0, 1, 0, 1, 0])
    assert {k: int(m.sum()) for k, m in confusion_masks(y, p).items()} == confusion_counts(y, p)
    assert confusion_counts(y, p) == {"TP": 2, "FP": 1, "FN": 1, "TN": 2}


def main() -> int:
    failures = []
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_"):
            continue
        try:
            fn()
            print(f"{name}: PASS")
        except Exception as exc:
            failures.append(name)
            print(f"{name}: FAIL {type(exc).__name__}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
