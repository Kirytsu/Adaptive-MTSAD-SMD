"""The one place a detector's scores are lined up with labels, one value per evaluated point.

A detector scores at one of four grains (`ScoreResolution`); the metrics need every score
beside its label. `PointAlignment` holds the label array that goes with a grain and the
expansion from windows to timesteps, so the evaluation never branches on the resolution
itself.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tsad.data import expand_windows
from tsad.detectors.base import ScoreResolution

from .postprocessing import cap_scores


def flatten_scores(scores: np.ndarray) -> np.ndarray:
    """Capped float32 scores, 2D `(N, W)` flattened to `(N*W,)` — the one score the
    pipeline carries per detector, whatever shape the detector returned."""
    scores = cap_scores(np.asarray(scores, dtype=np.float32))
    return scores.reshape(-1) if scores.ndim == 2 else scores


def flatten_dims(dims):
    """Per-feature scores: `(N, W, D)` becomes `(N*W, D)`; anything else is unchanged."""
    if dims is None:
        return None
    dims = np.asarray(dims, dtype=np.float32)
    return dims.reshape(-1, dims.shape[-1]) if dims.ndim == 3 else dims


@dataclass(frozen=True)
class PointAlignment:
    """Labels for one detector's resolution, and how its scores line up with them.

    `labels` is the array the metrics score against: the tiled point labels for a window
    or timestep detector, CANDI's own per-window labels for `WINDOW_NATIVE` (valid at any
    stride, never tiled), and the raw per-timestep labels for `RAW_NATIVE` (Alves's
    unwindowed floors; `reference/CANDI/predictor.py` is the window-level protocol).
    """
    resolution: ScoreResolution
    window: int
    stride: int
    labels: np.ndarray

    @classmethod
    def for_resolution(cls, resolution: ScoreResolution, window: int, stride: int,
                       y_point: np.ndarray, y_window: np.ndarray, y_raw: np.ndarray):
        if resolution == ScoreResolution.WINDOW_NATIVE:
            labels = y_window
        elif resolution == ScoreResolution.RAW_NATIVE:
            labels = y_raw
        else:
            labels = y_point
        return cls(resolution, window, stride, labels)

    def check(self, scores: np.ndarray, model_name: str) -> None:
        """Refuse scores that are not the same stream as the labels."""
        expected = (len(self.labels) if self.resolution.is_native
                    else len(self.labels) // self.window)
        if len(scores) != expected:
            raise RuntimeError(
                f"{model_name}: {len(scores)} scores for {expected} "
                f"expected at {self.resolution} resolution — the two are "
                "not the same stream."
            )

    def points(self, values: np.ndarray) -> np.ndarray:
        """Per-timestep values from this detector's resolution.

        A timestep detector already reports one score per timestep; a classical one
        scores whole windows and its single decision covers every timestep beneath it, so
        it is expanded. `WINDOW_NATIVE` and `RAW_NATIVE` are never expanded: each is
        evaluated directly against its own label array.
        """
        if self.resolution.is_native:
            return np.asarray(values)
        return expand_windows(values, self.window, self.stride)

    def dim_points(self, dims):
        """Per-feature scores are one row per window, like the masks they are indexed by
        per timestep, so they tile the same way — except for the two native grains, whose
        rows are already one per window/timestep. A plain timestep detector's *main* score
        needs no expansion but its per-feature scores still do."""
        native = self.resolution in (ScoreResolution.WINDOW_NATIVE, ScoreResolution.RAW_NATIVE)
        if native or dims is None or len(dims) != len(self.labels) // self.window:
            return dims
        return expand_windows(dims, self.window, self.stride)

    def train_trace(self, train_scores: np.ndarray) -> np.ndarray:
        """The oriented train scores for the timeline, one per `stride_train` step. A
        timestep detector scores every position of every window, so the last column is
        the one score per window end that lines up with the test axis."""
        if self.resolution == ScoreResolution.TIMESTEP and len(train_scores) % self.window == 0:
            return train_scores.reshape(-1, self.window)[:, -1]
        return train_scores
