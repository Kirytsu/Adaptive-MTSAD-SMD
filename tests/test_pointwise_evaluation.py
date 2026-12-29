"""Results are reported per timestep, on windows that tile the test series.

A window-level score is a claim about the `window` timesteps under it. Reporting at the
window level hides how much of the series a number covers, and with an overlapping stride
the same timestep is counted several times. These tests pin the mapping, the delay
measure that depends on it, and the two diagnostics that were wrong at any level.

Run: python tests/test_pointwise_evaluation.py
"""
import dataclasses
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.config import ExperimentConfig, PreprocessConfig  # noqa: E402
from tsad.data import Preprocessor  # noqa: E402
from tsad.data.window import expand_windows  # noqa: E402
from tsad.evaluation.metrics import event_metrics  # noqa: E402


def _pack(window=12, stride_test=12, t_test=300):
    cfg = dataclasses.replace(
        ExperimentConfig(),
        preprocess=PreprocessConfig(
            window=window, stride_train=window, stride_test=stride_test,
            scaler="identity", val_fraction=0.2,
        ),
    )
    train = np.arange(600, dtype=np.float32).reshape(-1, 1) * np.ones((1, 3), dtype=np.float32)
    test = np.arange(t_test, dtype=np.float32).reshape(-1, 1) * np.ones((1, 3), dtype=np.float32)
    labels = np.zeros(t_test, dtype=np.int32)
    labels[100:130] = 1
    return Preprocessor(cfg.preprocess).process({"train": train, "test": test, "labels": labels})


def test_each_window_covers_its_own_timesteps_and_no_others():
    """One value per window becomes `window` timesteps, each written exactly once."""
    per_window = np.array([0, 1, 0, 1])
    expanded = expand_windows(per_window, window=3, stride=3)
    assert np.array_equal(expanded, [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1])


def test_an_overlapping_stride_is_refused():
    """With stride < window a timestep belongs to several windows, so there is no
    single value to report for it."""
    try:
        expand_windows(np.array([0, 1]), window=12, stride=7)
    except ValueError:
        return
    raise AssertionError("an overlapping stride was expanded anyway")


def test_the_pack_carries_point_labels_that_match_the_expanded_windows():
    pack = _pack()
    window = pack["meta"]["window"]
    n_windows = len(pack["x_test_seq"])
    expanded = expand_windows(np.zeros(n_windows, dtype=np.int32), window, window)
    assert len(pack["y_test_point"]) == len(expanded), "point labels do not tile the windows"
    assert np.array_equal(
        pack["y_test_point"], pack["y_test_raw"][: n_windows * window]
    ), "point labels are not the raw labels of the covered span"


def test_the_uncovered_tail_is_only_what_will_not_fill_a_window():
    pack = _pack(t_test=305)          # 25 windows of 12 leaves 5 timesteps over
    covered = len(pack["y_test_point"])
    assert 0 <= len(pack["y_test_raw"]) - covered < pack["meta"]["window"]


def test_delay_is_counted_in_timesteps_from_the_start_of_the_segment():
    """Segment [100, 130); first raw detection at 103; the delay is 3 timesteps."""
    y_true = np.zeros(200, dtype=np.int32)
    y_true[100:130] = 1
    prediction = np.zeros(200, dtype=np.int32)
    prediction[103:110] = 1

    metrics = event_metrics(y_true, prediction)
    assert metrics["Avg_Delay"] == 3.0, metrics["Avg_Delay"]
    assert metrics["Event_Recall"] == 1.0


def test_delay_is_not_the_miss_rate_in_disguise():
    """Two segments, one detected late and one missed: recall and delay must be able to
    disagree. The old measure returned 1 - Event_Recall for every input."""
    y_true = np.zeros(300, dtype=np.int32)
    y_true[50:80] = 1
    y_true[200:230] = 1
    prediction = np.zeros(300, dtype=np.int32)
    prediction[60:65] = 1                      # first segment detected 10 steps in

    metrics = event_metrics(y_true, prediction)
    assert metrics["Event_Recall"] == 0.5
    assert metrics["Avg_Delay"] == 10.0, (
        f"delay {metrics['Avg_Delay']} — a missed segment must not be scored as a delay"
    )


def test_delay_is_undefined_when_nothing_is_detected():
    y_true = np.zeros(100, dtype=np.int32)
    y_true[10:20] = 1
    metrics = event_metrics(y_true, np.zeros(100, dtype=np.int32))
    assert metrics["Event_Recall"] == 0.0
    assert np.isnan(metrics["Avg_Delay"])


def test_relative_delay_is_the_delay_over_the_segment_length():
    y_true = np.zeros(100, dtype=np.int32)
    y_true[10:20] = 1          # length 10, detected 2 steps in
    y_true[50:90] = 1          # length 40, detected 20 steps in
    prediction = np.zeros(100, dtype=np.int32)
    prediction[12:15] = 1
    prediction[70:75] = 1
    metrics = event_metrics(y_true, prediction)
    assert np.isclose(metrics["Relative_Delay"], np.mean([0.2, 0.5])), metrics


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
    print("\nall pointwise evaluation checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
