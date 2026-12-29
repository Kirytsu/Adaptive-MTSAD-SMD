"""One alignment step puts a detector's scores beside the labels of its resolution.

Run: python tests/test_point_alignment.py
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.detectors.base import ScoreResolution  # noqa: E402
from tsad.evaluation import PointAlignment  # noqa: E402

W = 4
Y_POINT = np.arange(12) % 2          # 3 windows of 4 timesteps
Y_WINDOW = np.array([0, 1, 1, 0, 1])  # stride-1 windows: one label each


def _align(resolution):
    return PointAlignment.for_resolution(resolution, W, W, Y_POINT, Y_WINDOW)


Y_LAST = np.arange(5) % 2             # stride-1 windows: the label of each window's last row


def _align_last(resolution):
    return PointAlignment.for_resolution(resolution, W, 1, Y_LAST, Y_WINDOW)


def test_each_resolution_scores_against_its_own_labels():
    assert _align(ScoreResolution.WINDOW).labels is Y_POINT
    assert _align(ScoreResolution.TIMESTEP).labels is Y_POINT
    assert _align(ScoreResolution.WINDOW_NATIVE).labels is Y_WINDOW


def test_only_a_window_detector_is_expanded_to_points():
    per_window = np.array([0.0, 1.0, 2.0])
    assert _align(ScoreResolution.WINDOW).points(per_window).tolist() == [0.0] * 4 + [1.0] * 4 + [2.0] * 4
    for native in (ScoreResolution.TIMESTEP, ScoreResolution.WINDOW_NATIVE):
        assert _align(native).points(per_window).tolist() == per_window.tolist()


def test_per_feature_scores_tile_unless_already_native():
    dims = np.ones((3, 2))            # one row per window, two features
    assert _align(ScoreResolution.TIMESTEP).dim_points(dims).shape == (12, 2)
    assert _align(ScoreResolution.WINDOW_NATIVE).dim_points(dims).shape == (3, 2)
    assert _align(ScoreResolution.WINDOW).dim_points(None) is None


def test_scores_of_the_wrong_length_are_refused():
    _align(ScoreResolution.WINDOW).check(np.zeros(3), "m")
    _align(ScoreResolution.TIMESTEP).check(np.zeros(12), "m")
    _align(ScoreResolution.WINDOW_NATIVE).check(np.zeros(5), "m")
    for resolution, n in ((ScoreResolution.WINDOW, 12), (ScoreResolution.TIMESTEP, 3),
                          (ScoreResolution.WINDOW_NATIVE, 12)):
        try:
            _align(resolution).check(np.zeros(n), "m")
        except RuntimeError:
            continue
        raise AssertionError(f"{resolution} accepted {n} scores")


def test_the_train_trace_keeps_the_window_end_of_a_timestep_detector():
    train = np.arange(8.0)             # two windows of 4 positions
    assert _align(ScoreResolution.TIMESTEP).train_trace(train).tolist() == [3.0, 7.0]
    assert _align(ScoreResolution.WINDOW).train_trace(train).tolist() == train.tolist()


def test_overlapping_windows_are_scored_on_their_last_row():
    assert _align(ScoreResolution.TIMESTEP).last_row is False
    assert _align_last(ScoreResolution.TIMESTEP).last_row is True
    scores = np.arange(20.0).reshape(5, 4)         # five windows of four positions
    assert _align_last(ScoreResolution.TIMESTEP).rows(scores).tolist() == [3.0, 7.0, 11.0, 15.0, 19.0]
    assert _align(ScoreResolution.TIMESTEP).rows(scores).tolist() == list(np.arange(20.0))
    assert _align_last(ScoreResolution.WINDOW).rows(np.arange(5.0)).tolist() == list(np.arange(5.0))
    assert _align_last(ScoreResolution.TIMESTEP).rows(np.array([1.0, np.nan, np.inf])).dtype == np.float32


def test_overlapping_windows_keep_one_label_one_score_per_window():
    for resolution in (ScoreResolution.WINDOW, ScoreResolution.TIMESTEP):
        align = _align_last(resolution)
        align.check(np.zeros(5), "m")
        assert align.points(np.arange(5.0)).tolist() == list(np.arange(5.0))
        assert align.dim_points(np.ones((5, 2))).shape == (5, 2)
        assert align.train_trace(np.arange(8.0)).tolist() == list(np.arange(8.0))
    try:
        _align_last(ScoreResolution.WINDOW).check(np.zeros(20), "m")
    except RuntimeError:
        return
    raise AssertionError("a tiled-length score stream was accepted at stride 1")


def main() -> int:
    failures = []
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_"):
            continue
        try:
            fn()
            print(f"  PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failures.append(name)
            print(f"  FAIL {name}: {exc}")
    print(f"\n{len(failures)} failing" if failures else "\nall passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
