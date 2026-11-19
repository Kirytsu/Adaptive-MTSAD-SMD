"""Threshold policy building for the cells that threshold as they stream."""
from __future__ import annotations

import time

from tsad.config import ThresholdConfig
from tsad.thresholds import build_policy


def streaming_policies(method: str, detectors, scores: dict, threshold: ThresholdConfig) -> dict:
    """One calibrated policy per model, for a scenario that thresholds as it streams.

    A streaming cell sees the detector's raw scores, so the policy calibrates on the
    raw validation scores too (`scores[model_name]["val"]`). Anything that would make raw
    and processed scores differ — a detector scoring the other way round, or score
    normalisation — would put the two on different scales, so it is refused rather than
    silently mixed.
    """
    if threshold.score_norm is not None:
        raise ValueError(
            "Streaming thresholds run on raw scores; score_norm="
            f"{threshold.score_norm!r} would scale only the reported ones."
        )
    policies = {}
    for detector in detectors:
        if detector.score_direction != "higher_is_worse":
            raise ValueError(
                f"{detector.model_name} scores {detector.score_direction}; a streaming "
                "threshold needs scores already oriented higher-is-worse."
            )
        policy = build_policy(method, threshold)
        if not policy.streaming:
            raise ValueError(f"{method!r} is a static policy; S3/S4 need a streaming one.")
        t0 = time.perf_counter()
        policy.calibrate(scores[detector.model_name]["val"])
        policy.calibrate_s = time.perf_counter() - t0
        policies[detector.model_name] = policy
    return policies
