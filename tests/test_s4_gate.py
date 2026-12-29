"""S4-gate: the scenario whose TTA update is gated by the streaming threshold's own
prediction. A scenario name that is not a known cell ("s4", "s4_pred") is rejected.

Seam under test: `experiments.run_experiment(cfg)` with `scenarios=["s4_gate"]`, the same
public entry point `test_window_native_evaluation.py` uses, not the cell functions'
internals.

Run: python tests/test_s4_gate.py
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

MACHINE = "_unittest_s4_gate"


def _drifting_raw_data(*_args, **_kwargs) -> dict:
    """Train/val stay stationary; the test stream drifts upward throughout."""
    rng = np.random.default_rng(0)
    n_feat = 3
    train = rng.normal(size=(600, n_feat)).astype(np.float32)
    n_test = 300
    drift = np.linspace(0.0, 6.0, n_test)[:, None]
    test = rng.normal(size=(n_test, n_feat)).astype(np.float32) + drift
    labels = np.zeros(n_test, dtype=np.int32)
    return {"train": train, "test": test, "labels": labels}


def _cfg(scenario: str, stride_test: int = 4, dynamic=("dspot",)) -> ExperimentConfig:
    return ExperimentConfig(
        data=DataConfig(dataset="SMD", machines=[MACHINE]),
        preprocess=PreprocessConfig(window=4, stride_train=1, stride_test=stride_test,
                                    scaler="standard", val_fraction=0.2),
        train=TrainConfig(batch_size=16, epochs=1, lr=1e-3, weight_decay=0.0, seed=0),
        tta=TTAConfig(method="m2n2", enabled=True, batch_size=8, lr=1e-3,
                      detrend=False),
        threshold=ThresholdConfig(static=["q99"], dynamic=list(dynamic), dspot_depth=10),   # tiny validation split
        scenarios=[scenario],
        models={"mlp": ModelConfig(enabled=True, params=MLPParams(latent_dim=8))},
    )


def _run(scenario: str, stride_test: int = 4, saved: list | None = None,
         dynamic=("dspot",), scores: dict | None = None) -> pd.DataFrame:
    """`saved`, when given, collects `(label, anomaly_score)` lengths of every artifact
    folder the run wrote, read before the run directory is cleaned up."""
    original = runner_module.ExperimentPipeline._load_raw_data
    runner_module.ExperimentPipeline._load_raw_data = _drifting_raw_data
    run_dir = ROOT / "runs" / "SMD" / MACHINE
    try:
        df = run_experiment(_cfg(scenario, stride_test, dynamic))
        if scores is not None:
            for path in run_dir.glob("**/anomaly_score.npy"):
                scores[path.parent.name] = np.load(path)
        if saved is not None:
            for label in run_dir.glob("**/label.npy"):
                saved.append((len(np.load(label)),
                              len(np.load(label.with_name("anomaly_score.npy")))))
        return df
    finally:
        runner_module.ExperimentPipeline._load_raw_data = original
        shutil.rmtree(run_dir, ignore_errors=True)


def test_s4_gate_runs_and_names_itself():
    df = _run("s4_gate")
    assert len(df) > 0
    assert df["Scenario"].iloc[0] == "S4"


def test_overlapping_windows_save_one_label_and_score_per_scored_row():
    """At stride 1 every window is scored on its last row: 300 - 4 + 1 rows, for the gated
    stream and for the ungated streaming threshold."""
    for scenario in ("s4_gate", "s3"):
        saved = []
        _run(scenario, stride_test=1, saved=saved)
        assert saved, f"{scenario} saved no artifacts"
        assert set(saved) == {(297, 297)}, f"{scenario}: {saved}"


def test_a_dynamic_threshold_starts_from_the_fitted_model_not_from_the_previous_stream():
    """The reference reloads the fitted weights at every online run (`Exp/MLP.py:174`). In
    S4-gate each streaming threshold adapts the model under its own gate, so R-DSPOT must see
    the same stream whether or not DSPOT ran before it."""
    alone, after_dspot = {}, {}
    _run("s4_gate", dynamic=("rdspot",), scores=alone)
    _run("s4_gate", dynamic=("dspot", "rdspot"), scores=after_dspot)
    key = next(k for k in alone if "rdspot" in k)
    assert key in after_dspot, sorted(after_dspot)
    assert np.array_equal(alone[key], after_dspot[key]), (
        "R-DSPOT's S4-gate scores depend on DSPOT having streamed first")


def _update_sizes(dynamic, hour=5):
    """The number of windows each `TTAManager.update` call of an S4-gate run got, in order."""
    import tsad.adaptation.manager as manager
    original, sizes = manager.TTAManager.update, []

    def spy(self, detector, x_batch, scores, external_mask=None):
        sizes.append(len(x_batch))
        return original(self, detector, x_batch, scores, external_mask=external_mask)

    manager.TTAManager.update = spy
    cfg_original = globals()["_cfg"]
    globals()["_cfg"] = lambda *a, **k: _with_hour(cfg_original(*a, **k), hour)
    try:
        _run("s4_gate", stride_test=1, dynamic=dynamic)
    finally:
        manager.TTAManager.update = original
        globals()["_cfg"] = cfg_original
    return sizes


def _with_hour(cfg, hour):
    import dataclasses
    return dataclasses.replace(cfg, threshold=dataclasses.replace(cfg.threshold, rdspot_hour=hour))


def test_rdspot_updates_per_batch_like_plain_dspot():
    # S4 is S2 with a streaming gate and nothing else: no policy holds windows back for its hour
    plain = _update_sizes(("dspot",))
    assert set(plain[:-1]) == {8} and sum(plain) == 297, plain          # one update per batch of 8
    assert _update_sizes(("rdspot",)) == plain


def test_s4_pred_and_bare_s4_are_rejected():
    for name in ("s4_pred", "s4"):
        try:
            _run(name)
        except ValueError as exc:
            assert name in str(exc) and "s4_gate" in str(exc)
        else:
            raise AssertionError(f"{name!r} ran")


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
    print("\nall S4-gate checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
