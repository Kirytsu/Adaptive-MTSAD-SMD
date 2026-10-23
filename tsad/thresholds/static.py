"""The static policies: a quantile of the validation split, and a POT fit of its tail.

Neither moves during the stream, so both inherit `update` unchanged from the base.
"""
from __future__ import annotations

import numpy as np

from tsad.config import ThresholdConfig

from .base import ThresholdPolicy, quantile_name, quantile_threshold
from .gpd import fit_gpd, gpd_quantile


class QuantilePolicy(ThresholdPolicy):
    """The naive static threshold: the (1 - target_fpr) quantile of validation scores.

    `target_fpr` is `cfg.target_fpr` for the generic "quantile" entry; an explicit "q95" entry
    carries its own level, so one run can hold several quantile rows beside POT and the oracle.
    """

    def __init__(self, cfg: ThresholdConfig, target_fpr: float | None = None):
        super().__init__(cfg)
        self.target_fpr = cfg.target_fpr if target_fpr is None else target_fpr
        self.name = quantile_name(self.target_fpr)   # "q99" at 0.01: the name rows and folders carry

    def calibrate(self, val_scores, test_scores=None, test_labels=None) -> float:
        val = np.asarray(val_scores, dtype=np.float64).ravel()
        return self._set(quantile_threshold(val, self.target_fpr))


class PotPolicy(ThresholdPolicy):
    """Peak-over-threshold (Siffer et al., KDD 2017) fitted on the validation split.

    Two numbers, easy to swap by accident, so both are named against OmniAnomaly's:

    | here                    | OmniAnomaly `pot_eval`  | meaning                    |
    |-------------------------|-------------------------|----------------------------|
    | `cfg.pot_init_quantile` | `level` (0.02, negated) | quantile of initial t      |
    | `risk`                  | `q` (1e-3)              | detection level, tail risk |

    OmniAnomaly passes `min_extrema=True`, which negates the scores and turns its
    `level=0.02` into the 0.98 quantile (`reference/OmniAnomaly/omni_anomaly/spot.py:186`);
    its scores are log-likelihoods, where low is anomalous. Ours are already
    higher-is-worse, so `init_quantile=0.98` is the same calibration point. Its risk is
    1e-3; ours is `cfg.target_fpr`, so the whole pipeline aims at one false-positive rate.

    This is the paper's POT: the extreme quantile of a maximum-likelihood GPD fit at risk `risk`.
    OmniAnomaly's `pot_eval` runs `SPOT.run(dynamic=False)`, which replaces the extreme quantile by
    the initial threshold at the first test score above it and reports the mean of its thresholds
    (`spot.py:426-429`, `eval_methods.py:141`), so its number is close to the initial quantile.
    The paper is followed, not that script (decided 2026-10-12).
    """

    name = "pot"

    def __init__(self, cfg: ThresholdConfig):
        super().__init__(cfg)
        self.init_quantile = cfg.pot_init_quantile
        self.risk = cfg.target_fpr

    def calibrate(self, val_scores, test_scores=None, test_labels=None) -> float:
        val = np.asarray(val_scores, dtype=np.float64).ravel()
        # the reference indexes the sorted scores, `S[int(level * n)]` (`spot.py:195`), not an interpolated quantile
        t = float(np.sort(val)[int(self.init_quantile * len(val))])
        self.init_threshold = t
        peaks = val[val > t] - t
        if len(peaks) < 10:   # this project's guard (no reference value): too few peaks for a stable GPD fit
            print(f"    [POT] only {len(peaks)} peaks above t — falling back to the "
                  f"{1 - self.risk:.2%} quantile.")
            return self._set(quantile_threshold(val, self.risk))
        gamma, sigma = fit_gpd(peaks)
        z = gpd_quantile(t, gamma, sigma, n=len(val), n_peaks=len(peaks), risk=self.risk)
        print(f"    [POT] gamma={gamma:.4f} sigma={sigma:.4f} t={t:.4f} -> th={z:.4f}")
        return self._set(z)
