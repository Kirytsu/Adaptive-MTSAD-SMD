"""Per-machine rows plus simple, macro and micro aggregation, with deviation
across machines and seeds. None of the three terms has a reference definition, so this
project's own operational reading is
(and is documented in `tsad/reporting/aggregate.py`):

- simple: every (machine, seed) row is one independent sample — plain mean/std over all
  of them, machines and seeds both folded flat.
- macro: average each machine's own seeds first, then average those per-machine means —
  every machine counts once regardless of how many seeds ran on it (Alves's own protocol:
  "sigma across machines" and "sigma across runs" are reported separately).
- micro: pool raw confusion counts (TP/FP/FN/TN, summed across every row) and derive one
  Precision/Recall/F1 from the sums — every timestep counts once, so a machine with more
  test data has proportionally more say. AUROC/AUPRC have no micro form here: pooling raw
  scores across independently-fit, independently-scaled detectors is not a meaningful
  single ranking problem, so those two stay simple/macro only.

Seam under test: `tsad.reporting.aggregate.aggregate_results`, a pure function of the
in-memory results DataFrame `run.py` already builds — no pipeline run needed.

Run: python tests/test_result_aggregation.py
"""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.reporting.aggregate import aggregate_results  # noqa: E402

KEY = {"Scenario": "S1", "TTA": "None", "Model": "MLP", "Threshold": "q99", "Threshold type": "Static"}


def _row(machine, seed, f1, auroc, auprc, tp, fp, fn, tn, **extra):
    return {**KEY, "Machine": machine, "Seed": seed, "F1-score": f1, "Composite F-score": f1, "AUROC": auroc,
            "AUPRC": auprc, "TP": tp, "FP": fp, "FN": fn, "TN": tn, **extra}


def _two_machine_df():
    # Machine A: two seeds, F1 0.2 and 0.4 (mean 0.3). Machine B: one seed, F1 0.9.
    return pd.DataFrame([
        _row("A", 1, 0.2, 0.6, 0.3, tp=2, fp=8, fn=8, tn=82),
        _row("A", 2, 0.4, 0.6, 0.3, tp=4, fp=6, fn=6, tn=84),
        _row("B", 1, 0.9, 0.9, 0.8, tp=90, fp=10, fn=10, tn=890),
    ])


def test_simple_aggregation_treats_every_row_as_one_sample():
    """Mean of all three rows' F1 (0.2, 0.4, 0.9), not of the two per-machine means."""
    out = aggregate_results(_two_machine_df())
    row = out["simple"].iloc[0]
    assert np.isclose(row["F1-score"], np.mean([0.2, 0.4, 0.9]))
    assert row["N_Rows"] == 3


def test_macro_aggregation_gives_every_machine_equal_weight():
    """Machine A's two seeds average to 0.3 first; then (0.3 + 0.9) / 2 = 0.6 — not the
    simple mean of 0.5, which is what all-rows-flat would give."""
    out = aggregate_results(_two_machine_df())
    row = out["macro"].iloc[0]
    assert np.isclose(row["F1-score"], 0.6), f"macro F1 {row['F1']}, expected 0.6"
    assert row["N_Machines"] == 2


def test_micro_aggregation_pools_confusion_counts_before_deriving_f1():
    """Pooled TP=96, FP=24, FN=24 -> Precision=Recall=0.8 -> F1=0.8. This differs from
    both simple (0.5) and macro (0.6), which is the whole point of a third aggregation."""
    out = aggregate_results(_two_machine_df())
    row = out["micro"].iloc[0]
    assert np.isclose(row["Precision"], 0.8) and np.isclose(row["Recall"], 0.8)
    assert np.isclose(row["F1-score"], 0.8), f"micro F1 {row['F1']}, expected 0.8"
    # The absolute pooled counts must be true sums (96/24/24), not per-row averages —
    # Precision/Recall/F1 are scale-invariant ratios and cannot tell the two apart, so
    # this is checked separately.
    assert row["TP"] == 96 and row["FP"] == 24 and row["FN"] == 24


def test_simple_and_macro_report_deviation_across_their_own_unit():
    out = aggregate_results(_two_machine_df())
    simple_std = out["simple"].iloc[0]["F1-score std"]
    macro_std = out["macro"].iloc[0]["F1-score std"]
    # Simple's std is over 3 raw rows (0.2, 0.4, 0.9); macro's is over 2 machine means
    # (0.3, 0.9) — different populations, so they must not coincide.
    assert not np.isclose(simple_std, macro_std)
    # Sample standard deviation (ddof=1) — pandas' own default, and the standard choice
    # for a small sample of seeds/machines rather than the full population.
    assert np.isclose(simple_std, np.std([0.2, 0.4, 0.9], ddof=1))
    assert np.isclose(macro_std, np.std([0.3, 0.9], ddof=1))


def test_ranking_metrics_are_never_micro_aggregated():
    """AUROC/AUPRC have no micro form (declared, not an oversight) — the micro table must
    not claim one."""
    out = aggregate_results(_two_machine_df())
    assert "AUROC" not in out["micro"].columns
    assert "AUPRC" not in out["micro"].columns


def test_grouping_keeps_different_scenarios_models_and_thresholds_apart():
    df = _two_machine_df()
    other = _row("A", 1, 0.1, 0.5, 0.2, tp=1, fp=9, fn=9, tn=81)
    other.update({"Scenario": "S3", "Model": "USAD", "Threshold": "DSPOT",
                  "Threshold type": "Dynamic"})
    df = pd.concat([df, pd.DataFrame([other])], ignore_index=True)
    out = aggregate_results(df)
    assert len(out["simple"]) == 2, "S1/MLP/q99 and S3/USAD/dspot must stay separate rows"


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
    print("\nall result aggregation checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
