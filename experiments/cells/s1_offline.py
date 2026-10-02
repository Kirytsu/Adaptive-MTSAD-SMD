from typing import List

from experiments.cells.result import CellResult, Scenario
from tsad.detectors.base import BaseExecutor


def run_s1_offline(executors: List[BaseExecutor], scores: dict, train_s: dict,
                   infer_ms: dict) -> list[CellResult]:
    """
    Scenario 1: Static offline inference — no model updates.
    Uses the train/test scores the runner already computed (`scores[model_name]`) and the
    fit and test-scoring times it measured (`train_s`, `infer_ms`, by model name).
    """
    results = []
    for executor in executors:
        name = executor.model_name
        s = scores[name]
        results.append(CellResult(
            scenario=Scenario.S1,
            label="S1",
            model_name=name,
            anomaly_score_train=s["train"],
            anomaly_score_test=s["test"],
            anomaly_score_dim=s["dim_test"],
            train_s=train_s[name],
            update_s=0.0,
            infer_ms=infer_ms[name],
            tta_contamination=0.0,
            update_ratio=0.0,
        ))
    return results
