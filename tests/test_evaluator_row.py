"""The Evaluator is a pure row builder: constructible from `target_fpr` alone, it returns a
row and neither prints nor knows the dataset or machine (the caller records those).

Run: python tests/test_evaluator_row.py
"""
import contextlib
import io
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.evaluation import Evaluator  # noqa: E402
from tsad.evaluation.evaluator import TIMING_COLUMNS  # noqa: E402


def test_evaluate_returns_a_row_without_printing_or_run_identity():
    y = np.array([0] * 90 + [1] * 10)
    score = np.concatenate([np.linspace(0, 1, 90), np.linspace(2, 3, 10)])
    prediction = (score >= 1.5).astype(int)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        row = Evaluator(target_fpr=0.01).evaluate(
            "mlp", y, prediction, score, threshold_value=1.5,
            scenario="s1", threshold_method="q99", seed=7,
        )
    assert out.getvalue() == "", "the evaluator printed"
    assert "Dataset" not in row and "Machine" not in row
    assert row["Scenario"] == "S1" and row["Seed"] == 7 and row["Target FPR"] == 0.01
    assert row["F1-score"] == 1.0 and row["FPR"] == 0.0
    assert row["Composite F-score"] == 1.0 and row["Event recall"] == 1.0
    assert all(k in row for k in TIMING_COLUMNS) and np.isnan(row["TTA updates"])
    assert not {"Precision_PA", "F1_PA", "F1_c", "Sep_Gap", "Flagged_per_Anomaly"} & set(row)


def main() -> int:
    failures = []
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_"):
            continue
        try:
            fn()
            print(f"{name}: PASS")
        except Exception as exc:
            failures.append(name)
            print(f"{name}: FAIL {type(exc).__name__}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
