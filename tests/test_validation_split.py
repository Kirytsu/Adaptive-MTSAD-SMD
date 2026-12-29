"""The training file is split chronologically, and the tail is never trained on.

Thresholds calibrate on that tail, so the split has to be real: the windows a model
fits must not contain a timestep the calibration windows also contain.

Run: python tests/test_validation_split.py
"""
import dataclasses
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.config import ExperimentConfig, PreprocessConfig  # noqa: E402
from tsad.data import Preprocessor  # noqa: E402

T_TRAIN, T_TEST, D = 600, 300, 3


def _pack(val_fraction=0.2, window=12, stride_train=1, stride_test=7, **preprocess):
    cfg = dataclasses.replace(
        ExperimentConfig(),
        preprocess=PreprocessConfig(
            window=window,
            stride_train=stride_train,
            stride_test=stride_test,
            scaler="identity",
            val_fraction=val_fraction,
            **preprocess,
        ),
    )
    # A strictly increasing ramp: a value identifies the timestep it came from, so
    # overlap between the splits is visible as an interval overlap.
    train = np.arange(T_TRAIN, dtype=np.float32).reshape(-1, 1) * np.ones((1, D), dtype=np.float32)
    test = np.arange(T_TEST, dtype=np.float32).reshape(-1, 1) * np.ones((1, D), dtype=np.float32)
    labels = np.zeros(T_TEST, dtype=np.int32)
    labels[-30:] = 1
    return Preprocessor(cfg.preprocess).process({"train": train, "test": test, "labels": labels})


def test_the_pack_carries_a_validation_view_for_every_detector_input():
    pack = _pack()
    for key in ("x_val_seq", "x_val_feat"):
        assert key in pack, f"{key} missing from the data pack"
    assert len(pack["x_val_seq"]) == len(pack["x_val_feat"]), "views disagree on val size"
    assert len(pack["x_val_seq"]) > 0


def test_no_timestep_is_in_both_the_train_and_validation_windows():
    """The ramp makes each value its own timestep index."""
    pack = _pack()
    last_trained = float(pack["x_train_seq"].max())
    first_held_out = float(pack["x_val_seq"].min())
    assert last_trained < first_held_out, (
        f"train windows reach timestep {last_trained} but validation starts at {first_held_out}"
    )


def test_the_validation_split_is_the_configured_tail_fraction():
    pack = _pack(val_fraction=0.2)
    n_train, n_val = len(pack["x_train_seq"]), len(pack["x_val_seq"])
    share = n_val / (n_train + n_val)
    assert 0.15 <= share <= 0.25, f"validation is {share:.0%} of the training windows"


def test_a_larger_fraction_holds_out_more():
    small = _pack(val_fraction=0.1)
    large = _pack(val_fraction=0.3)
    assert len(large["x_val_seq"]) > len(small["x_val_seq"])
    assert len(large["x_train_seq"]) < len(small["x_train_seq"])


def test_the_test_split_is_untouched_by_the_validation_carve():
    pack = _pack()
    assert len(pack["x_test_seq"]) == len(pack["y_test"])


def test_the_default_validation_stride_is_every_timestep():
    """Pins the pre-`stride_val` behaviour: calibration windows at stride 1, whatever the
    test stride is, so adding the field moved no threshold input."""
    assert PreprocessConfig().stride_val == 1
    pack = _pack(stride_test=7)
    n_val = T_TRAIN - int(T_TRAIN * 0.8)
    assert len(pack["x_val_seq"]) == n_val - 12 + 1
    assert len(pack["x_val_seq"]) == len(pack["x_val_seq_minmax"])


def test_a_larger_validation_stride_gives_fewer_validation_windows():
    dense, sparse = _pack(), _pack(stride_val=5)
    assert len(sparse["x_val_seq"]) == (len(dense["x_val_seq"]) - 1) // 5 + 1
    assert len(sparse["x_val_seq"]) == len(sparse["x_val_seq_minmax"])
    assert len(sparse["x_train_seq"]) == len(dense["x_train_seq"])
    assert len(sparse["x_test_seq"]) == len(dense["x_test_seq"])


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
    print("\nall validation split checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
