"""The reproduction presets are data entered by hand from the CANDI paper's scripts. This is not
a test of the pipeline; it is a test that the data still matches its cited source, so a
script under `reference/` changing (it never should, but nothing enforces that) or a typo
introduced here is caught before it produces a silently-wrong comparison.

Run: python tests/test_repro_presets.py
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.configs import candi as repro_candi  # noqa: E402


def _script(*parts) -> str:
    return (ROOT / "reference" / pathlib.Path(*parts)).read_text(encoding="utf-8")


def test_candis_per_machine_per_alpha_settings_match_its_scripts():
    for (machine, alpha), expected in repro_candi._TUNED.items():
        script = _script("CANDI", "scripts", f"SMD_{machine}", f"SMD_{machine}_alpha_{alpha}.sh")
        assert f"BASE_LR {expected['lr']}" in script, (machine, alpha, "lr")
        assert f"STEPS {expected['steps']}" in script, (machine, alpha, "steps")
        assert f"GATING_INIT {expected['gating_init']}" in script, (machine, alpha, "gating")
        assert f"ANOMALY_RATIO {alpha}" in script, (machine, alpha, "ratio")


def test_candis_shared_settings_match_its_config():
    config_py = _script("CANDI", "config.py")
    assert re.search(r"_C\.DATA\.WIN_SIZE\s*=\s*10", config_py)
    assert re.search(r"_C\.TRAIN\.BATCH_SIZE\s*=\s*256", config_py)
    assert re.search(r"_C\.SOLVER\.MAX_EPOCH\s*=\s*30", config_py)


def test_candi_variant_carries_its_own_lr_steps_gating():
    cfg = repro_candi.build("2-1", 5.0)
    assert cfg.tta.method == "candi" and cfg.tta.enabled
    assert cfg.candi.lr == 0.1 and cfg.candi.steps == 5 and cfg.candi.gating_init == 0.5
    assert cfg.candi.anomaly_ratio == 5.0


def test_only_the_threshold_free_metrics_decide_the_verdict():
    """AUROC and AUPRC decide the verdict; F1 is reported beside the paper's value. CANDI takes
    F1 at one fixed percentile of the validation scores (`reference/CANDI/threshold.py:32`),
    which a different calibration split moves, so it cannot fail a reproduction on its own."""
    import pandas as pd
    from experiments.repro.verdict import verdicts

    df = pd.DataFrame([{"AUROC": 0.5, "F1": 0.1, "Scenario": "S1"}])
    paper = pd.Series({"AUROC": 0.6, "F1": 0.5})
    rows = {r["metric"]: r["verdict"] for r in
            verdicts(df, paper, "1-4", "mlp", "none", ("AUROC", "F1"), ["Scenario", "AUROC", "F1"])}
    assert rows["AUROC"].startswith("OUTSIDE"), rows
    assert rows["F1"] == "REPORTED", rows


def test_the_tolerance_widens_to_the_papers_own_spread():
    """A cell passes within the wider of 0.05 or the paper's standard deviation (CANDI's Table 7;
    Pretrained and M2N2 are deterministic in the paper, std 0, so they keep 0.05)."""
    import pandas as pd
    from experiments.repro.verdict import verdicts

    df = pd.DataFrame([{"AUROC": 0.70, "AUPRC": 0.30, "F1": 0.2, "Scenario": "S2"}])
    columns = ["Scenario", "AUROC"]

    def verdict(std):
        paper = pd.Series({"AUROC": 0.78, "AUPRC": 0.30, "F1": 0.2, "AUROC_std": std,
                           "AUPRC_std": 0.0, "F1_std": 0.0, "F1_reliable": True})
        return {r["metric"]: r["verdict"] for r in
                verdicts(df, paper, "2-1", "mlp", "candi", ("AUROC",), columns)}["AUROC"]

    assert verdict(0.0).startswith("OUTSIDE"), "0.08 off with no spread must fail"
    assert verdict(0.041).startswith("OUTSIDE"), "0.08 off is outside 0.041"
    assert verdict(0.09) == "PASS", "0.08 off is inside a spread of 0.09"


def test_the_papers_unreliable_f1_cells_are_marked_not_compared():
    import pandas as pd
    from experiments.repro.verdict import verdicts

    df = pd.DataFrame([{"AUROC": 0.9, "F1": 0.7, "Scenario": "S1"}])
    paper = pd.Series({"AUROC": 0.9, "F1": 0.1, "AUROC_std": 0.0, "F1_std": 0.0,
                       "F1_reliable": False})
    rows = {r["metric"]: r["verdict"] for r in
            verdicts(df, paper, "1-7", "mlp", "none", ("AUROC", "F1"), ["Scenario", "AUROC"])}
    assert rows["F1"].startswith("UNRELIABLE"), rows


def test_the_paper_table_has_every_machine_alpha_and_method():
    import pandas as pd

    table = pd.read_csv(ROOT / "scratch" / "repro" / "candi_paper_table.csv")
    keys = set(zip(table["machine"], table["alpha"], table["method"]))
    assert keys == {(m, a, k) for m in repro_candi.MACHINES for a in repro_candi.ALPHAS
                    for k in ("none", "m2n2", "candi")}, len(keys)
    row = table[(table.machine == "2-1") & (table.alpha == 5.0) & (table.method == "candi")].iloc[0]
    assert (row.AUROC, row.AUROC_std, row.AUPRC, row.AUPRC_std) == (0.780, 0.041, 0.348, 0.021)
    assert (table[table.method != "candi"][["AUROC_std", "AUPRC_std", "F1_std"]] == 0).all().all()
    unreliable = table[~table.F1_reliable]
    assert set(zip(unreliable.machine, unreliable.alpha)) == {("1-7", 0.5), ("1-7", 1.0)}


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
    print("\nall reproduction preset checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
