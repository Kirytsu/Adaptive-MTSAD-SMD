"""Generalised Pareto tail fitting, shared by the two extreme-value policies.

POT fits it once on the validation split; DSPOT refits it as the stream produces peaks.
Keeping the fit here means the two cannot drift apart.
"""
from __future__ import annotations

import numpy as np


def fit_gpd(peaks: np.ndarray) -> tuple[float, float]:
    """(gamma, sigma) of a generalised Pareto fitted to the excesses, by MLE.

    `spot.py` solves for the same maximum-likelihood estimate with Grimshaw's method, but its
    gamma=0 candidate uses `L = n*(1+log(mean))` (`spot.py:290`, repeated at 774, 1284 and
    1774), the wrong sign for the exponential log-likelihood, so that candidate can beat the
    true optimum: on GPD(-0.2) data it returned gamma=0 where this fit recovers -0.21. The flipped sign makes
    the choice depend on the score units: with a peak mean above 1/e the candidate's value is positive and every
    correct log-likelihood is negative, so gamma=0 always wins (`tests/test_ndt_dspot_against_reference.py`).
    SciPy's MLE is the correct estimate, not a copy of that behaviour. A degenerate fit falls back to the method of
    moments.
    """
    from scipy.stats import genpareto

    peaks = np.asarray(peaks, dtype=np.float64)
    try:
        gamma, _, sigma = genpareto.fit(peaks, floc=0.0)
    except Exception:
        gamma, sigma = np.nan, np.nan
    if not np.isfinite(gamma) or not np.isfinite(sigma) or sigma <= 0:
        mu_p, var_p = float(np.mean(peaks)), float(np.var(peaks))
        gamma = 0.5 * (1.0 - mu_p ** 2 / (var_p + 1e-10))
        sigma = max(mu_p * (1.0 - gamma), 1e-10)
    return float(gamma), float(sigma)


def gpd_quantile(t: float, gamma: float, sigma: float, n: int, n_peaks: int, risk: float) -> float:
    """SPOT's `_quantile` (`reference/OmniAnomaly/omni_anomaly/spot.py:373`)."""
    r = n * risk / max(n_peaks, 1)
    if abs(gamma) < 1e-8:
        return float(t - sigma * np.log(r))
    return float(t + (sigma / gamma) * (r ** (-gamma) - 1.0))



def back_mean(x: np.ndarray, d: int) -> np.ndarray:
    """Moving average of depth `d` (`spot.py:1029`, `backMean`)."""
    cumulative = np.cumsum(np.insert(np.asarray(x, dtype=np.float64), 0, 0.0))
    return (cumulative[d:] - cumulative[:-d]) / d
