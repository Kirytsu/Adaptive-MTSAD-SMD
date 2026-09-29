from typing import List

from tsad.detectors.base import BaseExecutor


def run_s1_offline(executors: List[BaseExecutor], scores: dict) -> list[dict]:
    """
    Scenario 1: Static offline inference — no model updates.
    Uses the train/test scores the runner already computed (`scores[model_name]`).
    """
    results = []
    for executor in executors:
        s = scores[executor.model_name]
        results.append({
            "scenario": "S1",
            "model_name": executor.model_name,
            "anomaly_score_train": s["train"],
            "anomaly_score_test": s["test"],
            "anomaly_score_dim": s["dim_test"],
            "prediction_dyn": None,   # No dynamic threshold in offline mode
            "train_s": executor.train_s,
            "update_s": 0.0,
            "infer_ms": executor.infer_ms,
            "tta_contamination": 0.0,
            "update_ratio": 0.0,
        })
    return results
