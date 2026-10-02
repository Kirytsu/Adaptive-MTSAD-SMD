"""Gate calibration: what an adaptive detector's TTA strategy calibrates on."""
from __future__ import annotations

import numpy as np

from tsad.adaptation import TTACalibration
from tsad.config import ThresholdConfig
from tsad.detectors.base import ScoreResolution
from tsad.evaluation import cap_scores
from tsad.thresholds import build_policy


def calibrate_gate(executor, x_val: np.ndarray, val_score: np.ndarray,
                   threshold: ThresholdConfig) -> TTACalibration | None:
    """Hand an adaptive detector's strategy what it calibrates on, including the frozen
    threshold its gate needs. A static detector has no strategy; it gets None.

    M2N2 gates per timestep, so the gate threshold is calibrated on per-timestep
    validation scores — the same quantity the stream will produce — rather than on the
    window means the reported thresholds use.
    """
    if not getattr(executor, "is_adaptive", False):
        return None
    point_scores = cap_scores(
        np.asarray(val_score).reshape(-1)
        if executor.score_resolution == ScoreResolution.TIMESTEP
        else executor.point_scores(x_val).reshape(-1)
    )
    policy = build_policy("quantile", threshold)
    gate_tau = policy.calibrate(point_scores)
    print(f"  - [{executor.model_name}] gate tau={gate_tau:.6f} "
          f"(per-timestep, from {len(point_scores)} validation points)")
    # CANDI builds its reference sets from the windows; M2N2 needs only the scores.
    return TTACalibration(point_scores=point_scores, windows=x_val,
                          scores=val_score, gate_tau=gate_tau)
