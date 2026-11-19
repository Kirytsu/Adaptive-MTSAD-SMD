import time
from typing import List

import numpy as np

from experiments.cells.result import CellResult, Scenario, StepClock, threshold_timing
from tsad.detectors.base import Detector


def run_s3_threshold(detectors: List[Detector], n_windows: int, scores: dict, timing: dict,
                     policies: dict, batch_size: int = 1) -> list[CellResult]:
    """
    Scenario 3: frozen weights, a streaming threshold. Nothing adapts and nothing detrends
    (the detrender is M2N2's adaptation), so the stream scores exactly as S1 does and the
    model is not run again: the threshold walks S1's stored test scores in the same
    `batch_size` steps the streaming loop would take, `batch_size` windows at a time.
    """
    results = []
    for detector in detectors:
        name = detector.model_name
        s = scores[name]
        policy = policies[name]
        test = s["test"]
        per_window = len(test) // n_windows     # 1 per window, or W when windows tile
        step = max(1, int(batch_size)) * per_window

        preds, traces, clock = [], [], StepClock()
        for start in range(0, len(test), step):
            batch = test[start:start + step]
            t0 = time.perf_counter()
            batch_preds, batch_trace = policy.predict(batch)
            clock.add(time.perf_counter() - t0, len(batch))
            preds.append(batch_preds)
            traces.append(batch_trace)
        final_preds = policy.finalize(test, np.concatenate(preds))
        final_ths = np.concatenate(traces)
        print(f"  - [{name}] Mean threshold={np.mean(final_ths):.4f} | "
              f"Alarm rate={np.mean(final_preds):.2%}")

        results.append(CellResult(
            scenario=Scenario.S3,
            label=f"S3+DYN_{policy.name.upper()}",
            model_name=name,
            anomaly_score_train=s["train"],
            anomaly_score_test=test,
            anomaly_score_dim=s["dim_test"],
            timing=threshold_timing(timing[name], policy, clock),
            anomalies_trained_on=0.0,
            update_ratio=0.0,
            prediction_dyn=final_preds,
            threshold_trace=final_ths,
        ))
    return results
