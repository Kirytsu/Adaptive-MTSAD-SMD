"""The threshold as a second detector on the score stream: Tukey's far-out fence of the recent hourly peaks.

This project's own method (the user, 2026-10-31), a candidate beside `dspot_recal`. A typical hour's peak is normal, and a
score far above it is an anomaly: the threshold is Q3 + 3 x IQR (Tukey 1977) of the highest score of each of the last
`peak_fence_days` days' hours, validation's first, recomputed at every completed hour. Quartiles ignore a few huge
peaks, so an anomaly does not move it; a quiet day does not pull it down; a lasting shift enters as it fills the memory.
S4-gate uses the same fence twice: alarms at the far-out fence (k = 3), and the model learns only under the inner fence
(k = 1.5, `peak_fence_gate_k`): alarm on what is clearly anomalous, learn only from what is clearly normal.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from tsad.config import ThresholdConfig

from .base import ThresholdPolicy

class PeakFencePolicy(ThresholdPolicy):
    name = "peak_fence"
    streaming = True

    def __init__(self, cfg: ThresholdConfig):
        super().__init__(cfg)
        self.hour = int(cfg.dspot_recal_hour)
        self.k = float(cfg.peak_fence_k)
        self._peaks: deque[float] = deque(maxlen=int(cfg.peak_fence_days) * int(cfg.dspot_depth) // self.hour)
        self._top = float("-inf")
        self._seen = 0

    def _fence(self) -> float:
        q1, q3 = np.percentile(self._peaks, [25, 75])
        return float(q3 + self.k * (q3 - q1))

    def calibrate(self, val_scores, test_scores=None, test_labels=None) -> float:
        val = np.asarray(val_scores, dtype=np.float64).ravel()
        if len(val) < self.hour:
            raise ValueError(f"peak_fence needs at least one hour ({self.hour}) of validation scores; got {len(val)}.")
        self._peaks.extend(float(val[i:i + self.hour].max()) for i in range(len(val) % self.hour, len(val), self.hour))
        return self._set(self._fence())

    def update(self, score: float) -> float:
        threshold = self._require()
        self._top = max(self._top, float(score))
        self._seen += 1
        if self._seen == self.hour:
            self._peaks.append(self._top)
            self._top, self._seen = float("-inf"), 0
            self._current = self._fence()
        return threshold
