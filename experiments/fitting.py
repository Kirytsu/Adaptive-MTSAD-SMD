"""Detector setup: build from the config, fit, and score once.

A detector returns what it computed and never carries a run's scores as one of its own
fields; the scores, timings and gate calibrations come back as dicts keyed by model name.
"""
from __future__ import annotations

import time

from tsad.config import ExperimentConfig
from tsad.detectors.registry import build_detector, detector_input, resolve
from tsad.evaluation import flatten_dims, flatten_scores

from experiments.gate import calibrate_gate


def build_executors(cfg: ExperimentConfig, model_names: list, meta: dict) -> list:
    keys = []
    for name in model_names:
        key = resolve(name)
        if key not in keys:
            keys.append(key)
    if not keys:
        raise ValueError(f"No supported models requested: {model_names}")
    return [
        build_detector(key, cfg.models[key].params, cfg.train, cfg.tta,
                       meta["n_feat"], meta["window"])
        for key in keys
    ]


def fit_executors(executors, views: dict) -> dict:
    """Fits and calibrates every executor; returns the fit time per model name."""
    train_s = {}
    for executor in executors:
        x_train = detector_input(executor, views, "train")
        print(f"  - Fitting {executor.model_name} on {x_train.shape}")
        t0 = time.perf_counter()
        executor.fit(x_train)
        train_s[executor.model_name] = time.perf_counter() - t0
        # Anything a detector must learn from data it was not fitted on — LSTM-AE's
        # Mahalanobis statistics, CANDI's reference sets — comes from here.
        executor.calibrate(detector_input(executor, views, "val"))
        executor.snapshot()
    return train_s


def score_executors(executors, views: dict, cfg: ExperimentConfig):
    """Scores each executor once. Returns `(scores, infer_ms, calibration)`, each keyed by
    model name: the train/val/test scores, the time to score the test windows (S1's
    inference time), and, for an adaptive model, what its TTA strategy calibrates on."""
    scores, infer_ms, calibration = {}, {}, {}
    for executor in executors:
        name = executor.model_name
        x_train = detector_input(executor, views, "train")
        x_val = detector_input(executor, views, "val")
        x_test = detector_input(executor, views, "test")

        train_score, train_dim = executor.score(x_train)
        # Held out from fitting: this is what a threshold policy calibrates on.
        val_score, _ = executor.score(x_val)
        t0 = time.perf_counter()
        test_score, test_dim = executor.score(x_test)
        infer_ms[name] = (time.perf_counter() - t0) * 1000

        scores[name] = {
            "train": flatten_scores(train_score),
            "dim_train": flatten_dims(train_dim),
            "val": flatten_scores(val_score),
            "test": flatten_scores(test_score),
            "dim_test": flatten_dims(test_dim),
        }
        gate = calibrate_gate(executor, x_val, scores[name]["val"], cfg.threshold)
        if gate is not None:
            calibration[name] = gate

        print(
            f"  - [{name}] "
            f"train_windows={len(scores[name]['train'])} "
            f"val_windows={len(scores[name]['val'])} "
            f"test_windows={len(scores[name]['test'])}"
        )
    return scores, infer_ms, calibration
