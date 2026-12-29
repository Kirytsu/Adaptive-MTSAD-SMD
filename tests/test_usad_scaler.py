"""USAD reads the config's own `preprocess.scaler`, like every other detector. Min-max puts test values hundreds of training ranges outside [0, 1]: USAD's S1 AUROC
averaged 0.661 on 1-1, 1-4, 1-7 and 3-2; with the standard scaler and the same sigmoid decoder it averaged 0.790
(`scratch/results/usad_scaling.csv`).

Run: python tests/test_usad_scaler.py
"""
import dataclasses
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.config import (  # noqa: E402
    ExperimentConfig, MLPParams, PreprocessConfig, TrainConfig, TTAConfig, USADParams,
)
from tsad.data import Preprocessor  # noqa: E402
from tsad.detectors.registry import build_detector, input_key  # noqa: E402

T_TRAIN, T_TEST, D = 600, 300, 3


def _pack(scaler="standard"):
    cfg = dataclasses.replace(
        ExperimentConfig(),
        preprocess=PreprocessConfig(window=12, stride_train=1, stride_test=12, scaler=scaler),
    )
    rng = np.random.default_rng(0)
    train = rng.normal(loc=5.0, scale=3.0, size=(T_TRAIN, D)).astype(np.float32)
    test = rng.normal(loc=5.0, scale=3.0, size=(T_TEST, D)).astype(np.float32)
    labels = np.zeros(T_TEST, dtype=np.int32)
    return Preprocessor(cfg.preprocess).process({"train": train, "test": test, "labels": labels})


def test_usad_reads_the_configured_scaler_not_a_min_max_view():
    pack = _pack(scaler="standard")
    detector = build_detector("usad", USADParams(), TrainConfig(seed=2026), TTAConfig(), n_feat=D, window=12)
    key = input_key(detector, "test")
    assert key == "x_test_seq", f"usad reads {key!r}, not the configured scaler's view"
    values = pack[key]
    assert values.max() > 1.0 or values.min() < 0.0, "usad's input looks min-max scaled"


def test_every_other_detector_still_reads_the_configured_scaler():
    pack = _pack(scaler="standard")
    detector = build_detector("mlp", MLPParams(latent_dim=4), TrainConfig(seed=2026), TTAConfig(),
                              n_feat=D, window=12)
    key = input_key(detector, "test")
    assert key == "x_test_seq"
    values = pack[key]
    assert values.max() > 1.0 or values.min() < 0.0, (
        "mlp's input looks min-max scaled; it should still be standard-scaled"
    )


def main() -> int:
    failures = []
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_"):
            continue
        print(f"{name}:")
        try:
            fn()
            print("  PASS")
        except Exception as exc:
            failures.append(f"{name}: {exc}")
            print(f"  FAIL: {type(exc).__name__}: {exc}")
    if failures:
        print(f"\n{len(failures)} failing")
        return 1
    print("\nall USAD scaler checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
