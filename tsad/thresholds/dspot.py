"""DSPOT: streaming peaks-over-threshold with the local drift removed.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from tsad.config import ThresholdConfig

from .base import ThresholdPolicy
from .gpd import back_mean, fit_gpd, gpd_quantile


class DspotPolicy(ThresholdPolicy):
    """DSPOT: SPOT on values with the local drift removed (Siffer et al., KDD 2017).

    Follows `dSPOT` in `reference/OmniAnomaly/omni_anomaly/spot.py:1039`. The calibration
    batch is the validation split; the drift depth `d` is `cfg.dspot_depth`; the risk is
    `cfg.target_fpr`. Each step compares `x_i - mean(W)` against the fitted extreme quantile,
    where `W` holds the last `d` values judged normal, so the reported threshold is
    `extreme_quantile + mean(W)` and follows a drifting stream.

    Parameters as the thesis runs use them (`configs/thesis.py`): initial quantile 0.95
    (`pot_init_quantile`), risk 0.01 (`target_fpr`), depth 1440 (`dspot_depth`, one day of SMD minutes). Calibrated on the validation
    split only; the initial threshold t is never refreshed on the stream.

    Three divergences from the reference, all deliberate:

    - The GPD is fitted by SciPy's numerical MLE rather than Grimshaw's solver. The same
      estimator in intent, but `spot.py:290` has a sign error in its gamma=0 candidate that
      makes it pick gamma=0 on heavy-tailed peaks (see `gpd.fit_gpd`); this is the correct fit.
    - The threshold recorded for a step is the one its alarm decision used; `spot.py`
      records the value *after* a refit, so its own trace does not reproduce its alarms.
    - Alarms feed neither the fit nor the drift window, matching `run(with_alarm=True)`. So a level
      shift that stays high leaves the window below the new level and every point alarms.
    """

    name = "dspot"
    streaming = True

    def __init__(self, cfg: ThresholdConfig):
        super().__init__(cfg)
        self.depth = int(cfg.dspot_depth)
        self.init_quantile = cfg.pot_init_quantile
        self.risk = cfg.target_fpr
        self.init_threshold: float | None = None
        self.extreme_quantile: float | None = None
        self._peaks: list[float] = []
        self._n = 0
        self._window: deque[float] = deque(maxlen=self.depth)

    @property
    def level(self) -> float:
        """The normal level: the median of the drift window (the memory's measure of level; DSPOT's own threshold
        still rides on the mean)."""
        return float(np.median(self._window))

    def calibrate(self, val_scores, test_scores=None, test_labels=None) -> float:
        val = np.asarray(val_scores, dtype=np.float64).ravel()
        d = self.depth
        if len(val) <= d + 20:   # this project's guard (no reference value): 20 points beyond the depth to fit on
            raise ValueError(
                f"dspot needs a calibration batch longer than its drift depth ({d}); "
                f"got {len(val)} validation scores."
            )
        relative = val[d:] - back_mean(val, d)[:-1]
        t = float(np.sort(relative)[int(self.init_quantile * len(relative))])

        self.init_threshold = t
        self._peaks = list(relative[relative > t] - t)
        self._n = len(relative)
        self._window = deque(val[-d:], maxlen=d)
        self.extreme_quantile = self._refit()
        print(f"    [DSPOT] d={d} t={t:.4f} peaks={len(self._peaks)} "
              f"-> extreme quantile {self.extreme_quantile:.4f}")
        return self._set(self.extreme_quantile + float(np.mean(self._window)))

    def _refit(self) -> float:
        peaks = np.asarray(self._peaks, dtype=np.float64)
        if len(peaks) < 10:   # this project's guard (no reference value): too few peaks for a stable GPD fit
            return float(self.init_threshold)
        gamma, sigma = fit_gpd(peaks)
        return gpd_quantile(
            self.init_threshold, gamma, sigma,
            n=self._n, n_peaks=len(peaks), risk=self.risk,
        )

    def update(self, score: float) -> float:
        drift = float(np.mean(self._window))
        threshold = self.extreme_quantile + drift      # what this step is judged by
        self._current = threshold
        relative = float(score) - drift

        if relative > self.extreme_quantile:           # alarm: excluded from the fit
            return threshold
        if relative > self.init_threshold:
            self._peaks.append(relative - self.init_threshold)
            self._n += 1
            self.extreme_quantile = self._refit()
        else:
            self._n += 1
        self._window.append(float(score))
        return threshold
