"""A cell's result is a typed record and scenarios are an enum, so a typo fails where it is made.

Run: python tests/test_cell_result.py
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.cells.result import CellResult, Scenario  # noqa: E402
from tsad.detectors.base import ScoreResolution  # noqa: E402

FIELDS = dict(
    scenario=Scenario.S1, label="S1", model_name="m",
    anomaly_score_train=np.zeros(2), anomaly_score_test=np.zeros(2), anomaly_score_dim=None,
    timing={}, anomalies_trained_on=0.0, update_ratio=0.0,
)


def _fails(**changes):
    try:
        CellResult(**{**FIELDS, **changes})
    except TypeError:
        return True
    return False


def test_a_complete_result_builds_and_a_static_one_has_no_prediction():
    result = CellResult(**FIELDS)
    assert result.prediction_dyn is None and result.threshold_trace is None


def test_a_misspelled_field_fails_at_construction():
    assert _fails(anomaly_scor_test=np.zeros(2)), "a misspelled extra field was accepted"
    bad = {k: v for k, v in FIELDS.items() if k != "anomaly_score_test"}
    try:
        CellResult(**bad, anomaly_score_tst=np.zeros(2))
    except TypeError:
        return
    raise AssertionError("a misspelled field name was accepted")


def test_a_missing_field_fails_at_construction():
    bad = {k: v for k, v in FIELDS.items() if k != "timing"}
    try:
        CellResult(**bad)
    except TypeError:
        return
    raise AssertionError("a result without timing was accepted")


def test_a_result_cannot_be_changed_after_construction():
    result = CellResult(**FIELDS)
    try:
        result.timing = {}
    except AttributeError:
        return
    raise AssertionError("a frozen result was assigned to")


def test_scenario_names_parse_and_unknown_names_fail():
    assert Scenario.parse(" S4_Gate ") is Scenario.S4_GATE
    for name in ("s4", "s4_pred"):
        try:
            Scenario.parse(name)
        except ValueError:
            continue
        raise AssertionError(f"{name!r} is not a scenario and must not parse")


def test_scenario_roles():
    assert [s for s in Scenario if s.adapts] == [Scenario.S2, Scenario.S4_GATE]
    assert [s for s in Scenario if s.saves_raw_scores] == [Scenario.S1, Scenario.S3]


def test_only_window_scores_are_expanded_to_timesteps():
    assert [r for r in ScoreResolution if not r.is_native] == [ScoreResolution.WINDOW]


def main() -> int:
    failures = []
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_"):
            continue
        print(name)
        try:
            fn()
            print("  PASS")
        except Exception as exc:
            failures.append(f"{name}: {exc}")
            print(f"  FAIL: {type(exc).__name__}: {exc}")
    if failures:
        print(f"\n{len(failures)} failing")
        return 1
    print("\nall cell result checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
