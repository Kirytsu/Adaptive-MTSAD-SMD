"""CANDI's own protocol scores one value per window and never expands it to points
(`reference/CANDI/models/mlp/modeling_mlp.py:46`, `reference/CANDI/datasets/build.py:104`),
at a stride that overlaps (`TEST_STEP=1` in every `results/SMD_*/MLP/*/config.txt`). This
project's evaluation used to require `stride_test == window` for every detector, a gap found
while trying to run the CANDI reproduction preset (`tsad/configs/repro_candi.py`) end to
end. These tests pin the `score_protocol="window_mean"` / `window_native` path that closes it,
through the real pipeline (`experiments.run_experiment`) rather than by re-deriving its
formulas.

Run: python tests/test_window_native_evaluation.py
"""
import pathlib
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.runner as runner_module  # noqa: E402
from tsad.config import (  # noqa: E402
    DataConfig, ExperimentConfig, MLPParams, ModelConfig, PreprocessConfig, TTAConfig, ThresholdConfig, TrainConfig,
)
from experiments import run_experiment  # noqa: E402

MACHINE = "_unittest_window_native"


def _synthetic_raw_data(*_args, **_kwargs) -> dict:
    rng = np.random.default_rng(0)
    n_feat = 3
    train = rng.normal(size=(400, n_feat)).astype(np.float32)
    test = rng.normal(size=(300, n_feat)).astype(np.float32)
    labels = np.zeros(300, dtype=np.int32)
    labels[150:170] = 1     # one anomalous segment, easy to separate
    test[150:170] += 8.0
    return {"train": train, "test": test, "labels": labels}


def _cfg(stride_test: int, score_protocol: str) -> ExperimentConfig:
    return ExperimentConfig(
        data=DataConfig(dataset="SMD", machines=[MACHINE]),
        preprocess=PreprocessConfig(window=4, stride_train=1, stride_test=stride_test,
                                    scaler="standard", val_fraction=0.2),
        train=TrainConfig(batch_size=16, epochs=1, lr=1e-3, weight_decay=0.0, seed=0),
        tta=TTAConfig(detrend=False),   # the config default is on; these tests pin the plain pipeline
        threshold=ThresholdConfig(static=["q99"], dynamic=[]),
        scenarios=["s1"],
        score_protocol=score_protocol,
        models={"mlp": ModelConfig(enabled=True, params=MLPParams(latent_dim=8))},
    )


def _run(stride_test: int, score_protocol: str = "window_mean") -> tuple[pd.DataFrame, int]:
    """Returns the metrics row(s) plus the length of the saved label array — the artifact
    the run actually evaluated against, read before the run directory is cleaned up."""
    original = runner_module.ExperimentPipeline._load_raw_data
    runner_module.ExperimentPipeline._load_raw_data = _synthetic_raw_data
    run_dir = ROOT / "runs" / "SMD" / MACHINE
    try:
        df = run_experiment(_cfg(stride_test, score_protocol))
        label_path = run_dir / "mlp" / "s1_q99" / "label.npy"
        label_len = len(np.load(label_path))
        return df, label_len
    finally:
        runner_module.ExperimentPipeline._load_raw_data = original
        shutil.rmtree(run_dir, ignore_errors=True)


def test_an_overlapping_test_stride_no_longer_crashes_a_candi_protocol_detector():
    """This is exactly the failure the CANDI reproduction preset hit: window=4, stride=1,
    `score_protocol="window_mean"` — `RuntimeError` before the fix, a metrics row
    now (`experiments/runner.py::_evaluate_results`'s `window_native` branch)."""
    df, _ = _run(stride_test=1)
    assert len(df) > 0, "no metrics row was produced"
    row = df.iloc[0]
    assert np.isfinite(row["AUROC"]) and np.isfinite(row["AUPRC"])


def test_the_window_native_score_is_not_expanded_to_points():
    """One score per window at stride 1: as many evaluated labels as windows
    ((300 - 4) // 1 + 1 = 297), never the raw series length (300) — confirms the
    `window_native` branch skipped `_to_points` rather than tiling by accident."""
    _, label_len = _run(stride_test=1)
    assert label_len == 297, f"evaluated at {label_len} labels, expected 297 windows"


def test_the_candi_protocol_detector_still_separates_the_injected_anomaly():
    """Not just "did not crash": the anomaly this test injected must actually be found,
    or the window-level score/label pairing introduced a silent misalignment."""
    df, _ = _run(stride_test=1)
    row = df.iloc[0]
    assert row["AUROC"] > 0.9, f"AUROC {row['AUROC']} — window-native scores misaligned?"


def test_the_default_m2n2_protocol_is_unaffected_by_the_window_native_branch():
    """The tiled path (stride_test == window, default `score_protocol="per_position"`) must still
    work exactly as before — the new branch is additive, gated on
    `score_resolution == "window_native"` only, which this detector never reports."""
    df, label_len = _run(stride_test=4, score_protocol="per_position")   # tiles: stride == window
    row = df.iloc[0]
    assert np.isfinite(row["AUROC"]) and np.isfinite(row["AUPRC"])
    assert label_len == ((300 // 4) * 4), "the tiled path's point-label length changed"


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
    print("\nall window-native evaluation checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
