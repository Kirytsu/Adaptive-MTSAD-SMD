"""S3 streams a threshold over frozen weights, so it must not detrend: the detrender is part
of M2N2's adaptation. With `tta.detrend` on, S3 never feeds the trend estimate, and S2 still does.

Seam under test: `experiments.run_experiment(cfg)`, with `Detector.observe` counted.

Run: python tests/test_s3_no_detrend.py
"""
import pathlib
import shutil
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.runner as runner_module  # noqa: E402
from tsad.config import (  # noqa: E402
    DataConfig, ExperimentConfig, MLPParams, ModelConfig, PreprocessConfig, TTAConfig, ThresholdConfig, TrainConfig,
)
from tsad.detectors.base import Detector  # noqa: E402
from experiments import run_experiment  # noqa: E402

MACHINE = "_unittest_s3_no_detrend"


def _raw_data(*_args, **_kwargs) -> dict:
    rng = np.random.default_rng(0)
    return {"train": rng.normal(size=(600, 3)).astype(np.float32),
            "test": rng.normal(size=(120, 3)).astype(np.float32),
            "labels": np.zeros(120, dtype=np.int32)}


def _observe_calls(scenario: str) -> int:
    cfg = ExperimentConfig(
        data=DataConfig(dataset="SMD", machines=[MACHINE]),
        preprocess=PreprocessConfig(window=4, stride_train=1, stride_test=1,
                                    scaler="standard", val_fraction=0.2),
        train=TrainConfig(batch_size=16, epochs=1, lr=1e-3, weight_decay=0.0, seed=0),
        tta=TTAConfig(method="m2n2", enabled=True, batch_size=8, lr=1e-3, detrend=True),
        threshold=ThresholdConfig(static=["q99"], dynamic=["dspot"], dspot_depth=50),   # 117 validation scores
        scenarios=[scenario],
        models={"mlp": ModelConfig(enabled=True, params=MLPParams(latent_dim=8))},
    )
    calls = []
    original_load = runner_module.ExperimentPipeline._load_raw_data
    original_observe = Detector.observe
    runner_module.ExperimentPipeline._load_raw_data = _raw_data
    Detector.observe = lambda self, x: (calls.append(len(x)), original_observe(self, x))[1]
    try:
        run_experiment(cfg)
    finally:
        runner_module.ExperimentPipeline._load_raw_data = original_load
        Detector.observe = original_observe
        shutil.rmtree(ROOT / "runs" / "SMD" / MACHINE, ignore_errors=True)
    return len(calls)


def test_s3_never_feeds_the_trend_estimate():
    assert _observe_calls("s3") == 0


def test_s2_still_feeds_it():
    assert _observe_calls("s2") > 0


if __name__ == "__main__":
    test_s3_never_feeds_the_trend_estimate()
    test_s2_still_feeds_it()
    print("PASS test_s3_no_detrend")
