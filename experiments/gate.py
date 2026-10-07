"""Gate calibration: what an adaptive detector's TTA strategy calibrates on."""
from __future__ import annotations

import numpy as np

from tsad.adaptation import TTACalibration
from tsad.config import ThresholdConfig
from tsad.detectors.base import ScoreResolution
from tsad.evaluation import cap_scores
from tsad.thresholds import build_policy


def calibrate_gate(detector, x_val: np.ndarray, val_score: np.ndarray,
                   threshold: ThresholdConfig) -> TTACalibration | None:
    """Hand an adaptive detector's strategy what it calibrates on, including the frozen
    threshold its gate needs. A static detector has no strategy; it gets None.

    M2N2 gates every position of every window, so the gate threshold is calibrated on the
    per-position validation scores — the same quantity the stream will produce — rather
    than on the one-per-row scores the reported thresholds use. `val_score` is therefore
    the detector's capped validation scores as it returned them, `(N, W)` for a timestep
    detector.
    """
    if not getattr(detector, "is_adaptive", False):
        return None
    point_scores = cap_scores(
        np.asarray(val_score).reshape(-1)
        if detector.score_resolution == ScoreResolution.TIMESTEP
        else detector.point_scores(x_val).reshape(-1)
    )
    policy = build_policy("quantile", threshold)
    gate_tau = policy.calibrate(point_scores)
    print(f"  - [{detector.model_name}] gate tau={gate_tau:.6f} "
          f"(per-timestep, from {len(point_scores)} validation points)")
    # CANDI builds its reference sets from the windows; M2N2 needs only the scores.
    return TTACalibration(point_scores=point_scores, windows=x_val,
                          scores=val_score, gate_tau=gate_tau)
