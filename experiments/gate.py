"""Gate calibration: what an adaptive detector's TTA strategy calibrates on."""
from __future__ import annotations

import dataclasses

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
    (`reference/M2N2/Exp/MLP.py:201-202`). For every detector that is its reported score at
    timestep resolution (the recurrent autoencoders' Mahalanobis distance included), so the gate
    and the reporting thresholds share one scale. `val_score` is the reported validation score,
    kept for CANDI's reference sets.

    The CANDI paper's M2N2 baseline reads the gate off the window-mean validation scores
    instead (`reference/CANDI/threshold.py:32`, `predictor.py:60-62`) and still compares it
    with per-timestep errors in the stream (`tta/m2n2/adapter_m2n2.py:26-27`): `tta.protocol`
    "candi" does the same.
    """
    if not getattr(detector, "is_adaptive", False):
        return None
    point_scores = cap_scores(np.asarray(detector.point_scores(x_val)).reshape(-1))
    # S2's gate is a frozen quantile; `gate_risk`, when set, is its level (the S4-gate's second policy
    # reads the same field), otherwise `target_fpr`.
    level = threshold.target_fpr if threshold.gate_risk is None else threshold.gate_risk
    policy = build_policy("quantile", dataclasses.replace(threshold, target_fpr=level))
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


def gate_tau_for(method: str, calibration: TTACalibration, tta: TTAConfig, threshold: ThresholdConfig,
                 test_scores: np.ndarray | None = None, test_labels: np.ndarray | None = None) -> float:
    """The frozen gate of S2 when the gate is the static threshold `method` ("q95", "pot", "best_f1", ...): that policy
    calibrated on the gate's own scores (the validation point scores, or their window means under `tta.protocol` "candi").
    `best_f1` reads labels, so it needs the frozen model's test scores in the gate's unit (window-level, one per label)."""
    policy = build_policy(method, threshold)
    # CANDI curates whole windows, so its gate is on window-mean scores whatever the protocol.
    window_level = tta.protocol == "candi" or tta.method.lower() == "candi"
    if policy.supervised and not window_level:
        raise ValueError(f"the {method} gate needs window-level scores; use tta.protocol='candi' with score_protocol='window_mean'")
    point_scores = calibration.point_scores
    gate_scores = (point_scores.reshape(len(calibration.windows), -1).mean(axis=1) if window_level else point_scores)
    if not policy.supervised:
        test_scores = test_labels = None
    return float(policy.calibrate(gate_scores, test_scores=test_scores, test_labels=test_labels))
