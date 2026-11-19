from typing import List

from experiments.cells.result import CellResult, Scenario
from tsad.detectors.base import Detector


def run_s1_offline(detectors: List[Detector], scores: dict, timing: dict) -> list[CellResult]:
    """
    Scenario 1: Static offline inference — no model updates.
    Uses the train/test scores the runner already computed (`scores[model_name]`) and the
    fit, validation and test-scoring times it measured (`timing`, by model name).
    """
    results = []
    for detector in detectors:
        name = detector.model_name
        s = scores[name]
        results.append(CellResult(
            scenario=Scenario.S1,
            label="S1",
            model_name=name,
            anomaly_score_train=s["train"],
            anomaly_score_test=s["test"],
            anomaly_score_dim=s["dim_test"],
            timing=dict(timing[name]),
            anomalies_trained_on=0.0,
            update_ratio=0.0,
        ))
    return results
