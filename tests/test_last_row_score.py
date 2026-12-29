"""At stride 1 every window is scored on its last row: one score and one label per row from
the `window`-th on, validation scores one per row in time order, the gate calibrated on every
position, and the tiled protocol (stride == window) unchanged.

Run: python tests/test_last_row_score.py
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.fitting import score_detectors  # noqa: E402
from experiments.gate import calibrate_gate  # noqa: E402
from tsad.config import ExperimentConfig, PreprocessConfig, ThresholdConfig, TTAConfig  # noqa: E402
from tsad.data import Preprocessor, sliding_windows  # noqa: E402
from tsad.detectors.base import ScoreResolution  # noqa: E402
from tsad.evaluation import PointAlignment  # noqa: E402
from tsad.thresholds.base import quantile_threshold  # noqa: E402

W = 4


class _RampDetector:
    """A timestep detector whose score of a position is the value at that position."""
    model_name = "ramp"
    registry_key = "mlp"                 # the registry's `seq` view
    score_resolution = ScoreResolution.TIMESTEP
    is_adaptive = False

    def score(self, x):
        return x[:, :, 0], None


def _views(stride_test: int, n_test: int = 20, n_train: int = 50) -> dict:
    pre = PreprocessConfig(window=W, stride_train=1, stride_test=stride_test,
                           scaler="identity", val_fraction=0.2)
    labels = (np.arange(n_test) % 3 == 0).astype(np.int32)
    raw = {"train": np.arange(n_train, dtype=np.float32).reshape(-1, 1),
           "test": np.arange(n_test, dtype=np.float32).reshape(-1, 1),
           "labels": labels}
    return Preprocessor(pre).process(raw)


def _score(views: dict, stride_test: int):
    cfg = ExperimentConfig(preprocess=PreprocessConfig(window=W, stride_test=stride_test))
    align = PointAlignment.for_resolution(
        ScoreResolution.TIMESTEP, W, stride_test,
        y_point=views["y_test_point"], y_window=views["y_test"])
    scores, _, _ = score_detectors([_RampDetector()], views, cfg, {"ramp": align})
    return scores["ramp"], align


def test_point_labels_are_the_last_row_of_each_window():
    raw = np.arange(20) % 3 == 0
    for stride, expected in ((1, raw[W - 1:]), (3, raw[W - 1::3]), (W, raw[:(20 // W) * W])):
        views = _views(stride)
        assert views["y_test_point"].tolist() == expected.astype(int).tolist(), stride
    views = _views(1)
    assert len(views["y_test_point"]) == len(views["x_test_seq"]) == 20 - (W - 1)


def test_a_toy_ramp_scores_each_row_with_its_own_value_and_drops_the_first_rows():
    views = _views(1)
    scores, align = _score(views, 1)
    assert scores["test"].tolist() == list(np.arange(W - 1, 20, dtype=np.float32))
    align.check(scores["test"], "ramp")
    assert len(scores["test"]) == len(views["y_test_point"])


def test_validation_scores_are_one_per_row_in_time_order():
    views = _views(1)
    scores, _ = _score(views, 1)
    val_rows = np.arange(40, 50, dtype=np.float32)[W - 1:]      # the last 10 of 50 training rows
    assert scores["val"].tolist() == val_rows.tolist()
    assert scores["train"].tolist() == list(np.arange(W - 1, 40, dtype=np.float32))


def test_tiled_windows_keep_every_position():
    views = _views(W)
    scores, _ = _score(views, W)
    assert scores["test"].tolist() == list(np.arange(20, dtype=np.float32))
    assert len(scores["test"]) == len(views["y_test_point"])


def test_the_gate_is_calibrated_on_every_position_of_every_window():
    rng = np.random.default_rng(0)
    val = rng.random((50, W)).astype(np.float32)

    class _Adaptive(_RampDetector):
        is_adaptive = True

        def point_scores(self, x):          # the quantity the stream gates on
            return val

    cal = calibrate_gate(_Adaptive(), np.zeros((50, W, 1)), val, ThresholdConfig(target_fpr=0.1),
                          TTAConfig())
    assert cal.gate_tau == quantile_threshold(val.reshape(-1), 0.1)
    assert cal.gate_tau != quantile_threshold(val[:, -1], 0.1)
    assert cal.point_scores.shape == (50 * W,)


def test_batch_labels_windowed_like_the_inputs_equal_the_tiled_point_labels():
    views = _views(W)
    windowed = sliding_windows(views["y_test_raw"].reshape(-1, 1), W, W)[:, :, 0]
    assert windowed.tolist() == views["y_test_point"].reshape(-1, W).tolist()
    overlapping = sliding_windows(views["y_test_raw"].reshape(-1, 1), W, 1)[:, :, 0]
    assert (overlapping.any(axis=1).astype(int) == _views(1)["y_test"]).all()


def test_offline_scoring_says_when_it_capped_non_finite_scores():
    """`cap_scores` turns NaN into 0 for every cell; S1 used to do it without a word, where the
    streaming cells warn."""
    import contextlib
    import io

    class _Nan(_RampDetector):
        def score(self, x):
            out = x[:, :, 0].copy()
            out[0, 0] = np.nan
            return out, None

    views = _views(1)
    cfg = ExperimentConfig(preprocess=PreprocessConfig(window=W, stride_test=1))
    align = PointAlignment.for_resolution(
        ScoreResolution.TIMESTEP, W, 1, y_point=views["y_test_point"], y_window=views["y_test"])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        score_detectors([_Nan()], views, cfg, {"ramp": align})
    assert "non-finite offline scores were capped" in out.getvalue(), out.getvalue()

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        score_detectors([_RampDetector()], views, cfg, {"ramp": align})
    assert "non-finite" not in out.getvalue()


def main() -> int:
    failures = []
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_"):
            continue
        print(f"{name}:")
        try:
            fn()
            print("  PASS")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{name}: {exc}")
            print(f"  FAIL: {type(exc).__name__}: {exc}")
    if failures:
        print(f"\n{len(failures)} failing")
        return 1
    print("\nall last-row checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
