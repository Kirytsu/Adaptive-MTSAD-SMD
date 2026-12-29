"""With `ThresholdConfig.s4_on_s2_scores`, S4-gate is S2's stream read by the streaming thresholds: the model adapts once,
under S2's static gate, and each dynamic policy (calibrated on S1's validation scores) walks the adapted test scores. No
second adaptation runs per threshold.

Run: python tests/test_s4_on_s2.py
"""
import dataclasses
import pathlib
import shutil
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import test_s4_gate as harness  # noqa: E402  (the same drifting stream)
import experiments.runner as runner_module  # noqa: E402
from experiments import run_experiment  # noqa: E402


def _run(scenarios, dynamic=("dspot",), on_s2=True, scores=None):
    cfg = dataclasses.replace(
        harness._cfg(scenarios[0], dynamic=dynamic), scenarios=list(scenarios),
        threshold=dataclasses.replace(harness._cfg("s2", dynamic=dynamic).threshold, s4_on_s2_scores=on_s2))
    original = runner_module.ExperimentPipeline._load_raw_data
    runner_module.ExperimentPipeline._load_raw_data = harness._drifting_raw_data
    run_dir = harness.ROOT / "runs" / "SMD" / harness.MACHINE
    try:
        df = run_experiment(cfg)
        if scores is not None:
            for path in run_dir.glob("**/anomaly_score.npy"):
                scores[path.parent.name] = np.load(path)
        return df
    finally:
        runner_module.ExperimentPipeline._load_raw_data = original
        shutil.rmtree(run_dir, ignore_errors=True)


def _labels(df):
    return sorted(set(df["Scenario"] + "|" + df["TTA"] + "|" + df["Threshold"]))


def test_s4_rows_come_from_s2s_adapted_scores_when_s2_ran_in_the_same_run():
    scores = {}
    df = _run(["s2", "s4_gate"], dynamic=("dspot", "rdspot"), scores=scores)
    assert _labels(df) == ["S2|M2N2|q99", "S4|M2N2|DSPOT", "S4|M2N2|R-DSPOT"], _labels(df)
    for method in ("dspot", "rdspot"):
        assert np.array_equal(scores["s2_m2n2_q99"], scores[f"s4_m2n2_{method}"]), method


def test_s4_alone_runs_the_s2_stream_itself():
    df = _run(["s4_gate"])
    assert _labels(df) == ["S4|M2N2|DSPOT"], _labels(df)


def test_s2_alone_reports_no_dynamic_row():
    assert _labels(_run(["s2"])) == ["S2|M2N2|q99"]


def test_without_the_flag_s4_still_streams_its_own_gate():
    scores = {}
    df = _run(["s2", "s4_gate"], on_s2=False, scores=scores)
    assert "S4|M2N2|DSPOT" in _labels(df)
    assert not np.array_equal(scores["s2_m2n2_q99"], scores["s4_m2n2_dspot"])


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
    print("\nall S4-on-S2 checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
