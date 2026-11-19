"""Detector setup: build from the config, fit, and score once.

A detector returns what it computed and never carries a run's scores as one of its own
fields; the scores, timings and gate calibrations come back as dicts keyed by model name.
"""
from __future__ import annotations

import numpy as np

from tsad.config import ExperimentConfig
from tsad.detectors.registry import build_detector, detector_input, resolve
from tsad.evaluation import cap_scores, flatten_dims
from tsad.utils.timing import timed

from experiments.gate import calibrate_gate


def build_detectors(cfg: ExperimentConfig, model_names: list, meta: dict) -> list:
    keys = []
    for name in model_names:
        key = resolve(name)
        if key not in keys:
            keys.append(key)
    if not keys:
        raise ValueError(f"No supported models requested: {model_names}")
    detectors = [
        build_detector(key, cfg.models[key].params, cfg.train, cfg.tta,
                       meta["n_feat"], meta["window"])
        for key in keys
    ]
    for detector in detectors:
        detector.set_score_protocol(cfg.score_protocol)
    return detectors


def fit_detectors(detectors, views: dict) -> dict:
    """Fits and calibrates every detector; returns, per model name, the fit time ("Train time (s)") and the time
    its own calibration on the validation split took (the start of "Validation time (s)")."""
    timing = {}
    for detector in detectors:
        x_train = detector_input(detector, views, "train")
        x_val = detector_input(detector, views, "val")
        print(f"  - Fitting {detector.model_name} on {x_train.shape}")
        _, fit_s = timed(detector.fit, x_train, x_val)
        # Anything a detector must learn from data it was not fitted on — LSTM-AE's
        # Mahalanobis statistics, CANDI's reference sets — comes from here.
        _, calibrate_s = timed(detector.calibrate, x_val)
        detector.snapshot()
        timing[detector.model_name] = {"Train time (s)": fit_s, "Validation time (s)": calibrate_s}
    return timing


def score_detectors(detectors, views: dict, cfg: ExperimentConfig, alignments: dict):
    """Scores each detector once. Returns `(scores, timing, calibration)`, each keyed by
    model name: the train/val/test scores one per row (`alignments[name].rows`), the time
    to score the validation windows and calibrate the gate ("Validation time (s)") and to score
    the test windows ("Inference time (ms/timestep)", S1's), and, for an adaptive model, what its
    TTA strategy calibrates on. The gate is calibrated on every position of every
    validation window, so it gets the scores before they are reduced to rows."""
    scores, timing, calibration = {}, {}, {}
    for detector in detectors:
        name = detector.model_name
        x_train = detector_input(detector, views, "train")
        x_val = detector_input(detector, views, "val")
        x_test = detector_input(detector, views, "test")

        train_score, train_dim = detector.score(x_train)
        # Held out from fitting: this is what a threshold policy calibrates on.
        (val_score, _), val_s = timed(detector.score, x_val)
        (test_score, test_dim), test_s = timed(detector.score, x_test)

        # `cap_scores` makes these finite wherever they are used; say so once, as the stream does.
        n_bad = sum(int(np.sum(~np.isfinite(s))) for s in (train_score, val_score, test_score))
        if n_bad:
            print(f"    [WARN] [{name}] {n_bad} non-finite offline scores were capped (`cap_scores`).")

        rows = alignments[name].rows
        scores[name] = {
            "train": rows(train_score),
            "dim_train": flatten_dims(train_dim),
            "val": rows(val_score),
            "test": rows(test_score),
            "dim_test": flatten_dims(test_dim),
        }
        gate, gate_s = timed(calibrate_gate, detector, x_val, cap_scores(np.asarray(val_score, dtype=np.float32)),
                             cfg.threshold, cfg.tta)
        # One offline call scores every test row: its per-timestep time has no spread, so no max.
        timing[name] = {"Validation time (s)": val_s + gate_s,
                        "Inference time (ms/timestep)": test_s * 1000 / max(1, len(rows(test_score)))}
        if gate is not None:
            calibration[name] = gate

        print(
            f"  - [{name}] "
            f"train_windows={len(scores[name]['train'])} "
            f"val_windows={len(scores[name]['val'])} "
            f"test_windows={len(scores[name]['test'])}"
        )
    return scores, timing, calibration
