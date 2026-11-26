"""
The two names every cell shares: which scenario it is, and what it hands back.

`Scenario` replaces the text names ("s1", "s4_gate", the `split("+")` and `startswith`
parsing); `CellResult` replaces the 11-key dict, so a misspelled field fails when the cell
builds its result instead of when the runner reads it back.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np



class Scenario(str, Enum):
    S1 = "s1"
    S2 = "s2"
    S3 = "s3"
    S4_GATE = "s4_gate"

    @classmethod
    def parse(cls, name: str) -> "Scenario":
        """A CLI / config scenario name."""
        key = name.lower().strip()
        try:
            return cls(key)
        except ValueError:
            valid = ", ".join(s.value for s in cls)
            raise ValueError(f"Unsupported scenario: {name} (choose from {valid})") from None

    @property
    def adapts(self) -> bool:
        """The weights move while streaming (S2, S4)."""
        return self in (Scenario.S2, Scenario.S4_GATE)

    @property
    def saves_raw_scores(self) -> bool:
        """S1 and S3 keep `raw_scores_*.npz` so a threshold sweep never reruns the model; S3's
        copy holds the same test scores as S1's (it walks S1's stored scores) beside its own cell."""
        return self in (Scenario.S1, Scenario.S3)


@dataclass(frozen=True)
class CellResult:
    """One detector's output from one cell, before thresholds and metrics.

    `label` is the text the metrics table shows in its Scenario column
    ("S2+M2N2", "S3+DYN_DSPOT", ...). `prediction_dyn` and `threshold_trace` are set only
    when a streaming policy predicted. Timing travels here, not on the detector: `timing` holds the
    row's timing columns (`tsad.evaluation.evaluator.TIMING_COLUMNS`) that apply to the cell.
    """
    scenario: Scenario
    label: str
    model_name: str
    anomaly_score_train: np.ndarray
    anomaly_score_test: np.ndarray
    anomaly_score_dim: Optional[np.ndarray]
    timing: dict
    anomalies_trained_on: float     # share of the stream's anomalous windows the update trained on
    update_ratio: float
    prediction_dyn: Optional[np.ndarray] = None
    threshold_trace: Optional[np.ndarray] = None
    # The adapting cells' unit counts (`ADAPTATION_COUNTS` in `tsad.evaluation.evaluator`); empty when nothing adapts.
    adaptation: dict = field(default_factory=dict)


class StepClock:
    """Time per timestep over a stream: one reading per batch, `seconds` over the batch's `steps`. The mean is the
    total over the total steps; the max is the slowest batch's time per timestep."""

    def __init__(self):
        self.seconds, self.steps, self.per_step = 0.0, 0, []

    def add(self, seconds: float, steps: int) -> None:
        self.seconds += seconds
        self.steps += steps
        if steps:
            self.per_step.append(seconds / steps)

    @property
    def mean(self) -> float:
        return self.seconds / self.steps if self.steps else float("nan")

    @property
    def max(self) -> float:
        return max(self.per_step, default=float("nan"))


def threshold_timing(base: dict, policy, clock: StepClock) -> dict:
    """`base` plus the threshold columns of a streaming cell: the policy's time per timestep (in microseconds), its
    calibration on the validation split added to "Validation time (s)", and, for a recalibrating policy, how many refits
    it applied, the time spent refitting (refused and skipped attempts included) and every attempt by outcome and
    trigger (`RECAL_COLUMNS` in `tsad.evaluation.evaluator`)."""
    out = {**base,
           "Validation time (s)": base.get("Validation time (s)", 0.0) + policy.calibrate_s,
           "Threshold update time (us/timestep)": clock.mean * 1e6,
           "Threshold update time (us/timestep) max": clock.max * 1e6}
    if policy.recalibrations is not None:
        out["Recalibrations"] = policy.recalibrations
        out["Recalibration time (s)"] = policy.recal_s
    if policy.recal_counts is not None:
        from tsad.evaluation.evaluator import RECAL_COLUMNS
        out.update({column: policy.recal_counts[key] for key, column in RECAL_COLUMNS.items()})
    return out
