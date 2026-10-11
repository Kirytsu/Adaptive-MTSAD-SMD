"""Gate calibration: what an adaptive detector's TTA strategy calibrates on."""
from __future__ import annotations

import numpy as np

from tsad.adaptation import TTACalibration
from tsad.config import ThresholdConfig, TTAConfig
from tsad.evaluation import cap_scores
from tsad.thresholds import build_policy


def calibrate_gate(detector, x_val: np.ndarray, val_score: np.ndarray,
                   threshold: ThresholdConfig, tta: TTAConfig) -> TTACalibration | None:
    """Hand an adaptive detector's strategy what it calibrates on, including the frozen
    threshold its gate needs. A static detector has no strategy; it gets None.

    M2N2 gates every position of every window, so the gate threshold is calibrated on the
    detector's per-position scores (`point_scores`), the quantity the stream gates on
    (`reference/M2N2/Exp/MLP.py:201-202`), not on the reported score: for the recurrent
    autoencoders that is a Mahalanobis distance on a different scale. `val_score` is the
    reported validation score, kept for CANDI's reference sets.

    The CANDI paper's M2N2 baseline reads the gate off the window-mean validation scores
    instead (`reference/CANDI/threshold.py:32`, `predictor.py:60-62`) and still compares it
    with per-timestep errors in the stream (`tta/m2n2/adapter_m2n2.py:26-27`): `tta.protocol`
    "candi" does the same.
    """
    if not getattr(detector, "is_adaptive", False):
        return None
    point_scores = cap_scores(np.asarray(detector.point_scores(x_val)).reshape(-1))
    policy = build_policy("quantile", threshold)
    if tta.protocol == "candi":
        gate_scores, unit = point_scores.reshape(len(x_val), -1).mean(axis=1), "window-mean"
    else:
        gate_scores, unit = point_scores, "per-timestep"
    gate_tau = policy.calibrate(gate_scores)
    print(f"  - [{detector.model_name}] gate tau={gate_tau:.6f} "
          f"({unit}, from {len(gate_scores)} validation points)")
    # CANDI builds its reference sets from the windows; M2N2 needs only the scores.
    return TTACalibration(point_scores=point_scores, windows=x_val,
                          scores=val_score, gate_tau=gate_tau)
