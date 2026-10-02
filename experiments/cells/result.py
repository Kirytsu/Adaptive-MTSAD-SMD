"""
The two names every cell shares: which scenario it is, and what it hands back.

`Scenario` replaces the text names ("s1", "s4_pred", the `split("+")` and `startswith`
parsing); `CellResult` replaces the 11-key dict, so a misspelled field fails when the cell
builds its result instead of when the runner reads it back.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np


class Scenario(str, Enum):
    S1 = "s1"
    S2 = "s2"
    S3 = "s3"
    S4_PRED = "s4_pred"
    S4_GATE = "s4_gate"

    @classmethod
    def parse(cls, name: str) -> "Scenario":
        """A CLI / config scenario name; "streaming" is the old spelling of S2."""
        key = name.lower().strip()
        key = "s2" if key == "streaming" else key
        try:
            return cls(key)
        except ValueError:
            raise ValueError(f"Unsupported scenario: {name}") from None

    @property
    def adapts(self) -> bool:
        """The weights move while streaming (S2, S4)."""
        return self in (Scenario.S2, Scenario.S4_PRED, Scenario.S4_GATE)

    @property
    def saves_raw_scores(self) -> bool:
        """S1 and S3 keep `raw_scores_*.npz` so a threshold sweep never reruns the model;
        S3 is separate from S1 because detrending moves the scores while streaming."""
        return self in (Scenario.S1, Scenario.S3)

    @property
    def streams_threshold(self) -> bool:
        """A streaming policy predicts per window (S3, S4); S1/S2 threshold post-hoc."""
        return self in (Scenario.S3, Scenario.S4_PRED, Scenario.S4_GATE)


@dataclass(frozen=True)
class CellResult:
    """One detector's output from one cell, before thresholds and metrics.

    `label` is the text the metrics table shows in its Scenario column
    ("S2+M2N2", "S3+DYN_DSPOT", ...). `prediction_dyn` and `threshold_trace` are set only
    when a streaming policy predicted. Timing travels here, not on the detector.
    """
    scenario: Scenario
    label: str
    model_name: str
    anomaly_score_train: np.ndarray
    anomaly_score_test: np.ndarray
    anomaly_score_dim: Optional[np.ndarray]
    train_s: float
    update_s: float
    infer_ms: float
    tta_contamination: float
    update_ratio: float
    prediction_dyn: Optional[np.ndarray] = None
    threshold_trace: Optional[np.ndarray] = None
