"""The one place a detector's scores are lined up with labels, one value per evaluated point.

A detector scores at one of three grains (`ScoreResolution`); the metrics need every score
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
    stride, never tiled; `reference/CANDI/predictor.py` is that window-level protocol).

    When the windows tile the series (`stride == window`) every position of a window is its
    own row. In every other case a row lies under several windows and each window is scored
    on its last row only (`last_row`), as OmniAnomaly does (`model.py:192-193`).
    """
    resolution: ScoreResolution
    window: int
    stride: int
    labels: np.ndarray

    @property
    def last_row(self) -> bool:
        return self.stride != self.window

    def rows(self, scores: np.ndarray) -> np.ndarray:
        """Capped float32 scores, one per evaluated row. A timestep detector's `(N, W)`
        array keeps each window's last column when the windows overlap and is flattened
        window after window when they tile; a 1D array is already one per row or window."""
        scores = cap_scores(np.asarray(scores, dtype=np.float32))
        if scores.ndim != 2:
            return scores
        return scores[:, -1] if self.last_row else scores.reshape(-1)

    @classmethod
    def for_resolution(cls, resolution: ScoreResolution, window: int, stride: int,
                       y_point: np.ndarray, y_window: np.ndarray):
        if resolution == ScoreResolution.WINDOW_NATIVE:
            labels = y_window
        else:
            labels = y_point
        return cls(resolution, window, stride, labels)

    def check(self, scores: np.ndarray, model_name: str) -> None:
        """Refuse scores that are not the same stream as the labels."""
        expected = (len(self.labels) if self.resolution.is_native or self.last_row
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
        it is expanded when the windows tile the series. `WINDOW_NATIVE` is never expanded:
        it is evaluated directly against its own label array, and under `last_row` a
        window's value belongs to its last row, one to one.
        """
        if self.resolution.is_native or self.last_row:
            return np.asarray(values)
        return expand_windows(values, self.window, self.stride)

    def dim_points(self, dims):
        """Per-feature scores are one row per window, like the masks they are indexed by
        per timestep, so they tile the same way — except for the native grain, whose
        rows are already one per window. A plain timestep detector's *main* score
        needs no expansion but its per-feature scores still do."""
        native = self.resolution == ScoreResolution.WINDOW_NATIVE
        if (native or self.last_row or dims is None
                or len(dims) != len(self.labels) // self.window):
            return dims
        return expand_windows(dims, self.window, self.stride)

    def train_trace(self, train_scores: np.ndarray) -> np.ndarray:
        """The oriented train scores for the timeline, one per `stride_train` step. A
        timestep detector scores every position of every window when the windows tile, so
        the last column is the one score per window end that lines up with the test axis;
        under `last_row` the scores are already one per window end."""
        if (self.resolution == ScoreResolution.TIMESTEP and not self.last_row
                and len(train_scores) % self.window == 0):
            return train_scores.reshape(-1, self.window)[:, -1]
        return train_scores
