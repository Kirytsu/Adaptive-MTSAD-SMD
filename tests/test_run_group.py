"""A config's `run_group` puts its runs in their own folder under `runs/`; without one the path is
the one every thesis cell already uses.

Run: python tests/test_run_group.py
"""
import dataclasses
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.run_folder as run_folder  # noqa: E402
from tsad.config import ExperimentConfig  # noqa: E402
from tsad.configs import candi as repro_candi  # noqa: E402


def _path(cfg):
    with tempfile.TemporaryDirectory() as tmp:
        original, run_folder.RUNS_DIR = run_folder.RUNS_DIR, pathlib.Path(tmp)
        try:
            folder = run_folder.RunFolder("SMD", "2-1", ["mlp"], cfg)
            return folder.path.relative_to(tmp).as_posix(), (folder.path / f"config_{folder.adapter}.json").exists()
        finally:
            run_folder.RUNS_DIR = original


def test_without_a_group_the_path_is_the_one_every_thesis_cell_uses():
    cfg = dataclasses.replace(ExperimentConfig(), run_group="")
    assert _path(cfg) == ("SMD/2-1/mlp", True)


def test_a_group_adds_one_folder_above_the_dataset():
    cfg = dataclasses.replace(ExperimentConfig(), run_group="repro_candi/alpha5_seed0")
    path, wrote_config = _path(cfg)
    assert path.startswith("repro_candi/alpha5_seed0/SMD/2-1/mlp"), path
    assert wrote_config


def test_each_reproduction_run_has_its_own_group():
    assert repro_candi.build("2-1", 5.0, seed=1).run_group == "repro_candi/alpha5_seed1"
    assert repro_candi.build_pretrained("2-1", seed=2, alpha=0.5).run_group == "repro_candi/alpha0.5_seed2"
    group = repro_candi.build_m2n2("2-1", 5.0, lr=0.03, gamma=0.9, seed=0).run_group
    assert group == "repro_candi/m2n2_alpha5_seed0_lr0.03_gamma0.9", group


def test_every_adapter_shares_one_model_folder_and_names_its_own_cells():
    adapters = []
    for method in ("m2n2", "candi"):
        cfg = dataclasses.replace(ExperimentConfig(), run_group="g",
                                  tta=dataclasses.replace(ExperimentConfig().tta, method=method, enabled=True))
        adapters.append(_path(cfg))
    assert adapters[0] == adapters[1] == ("g/SMD/2-1/mlp", True), adapters
    names = {run_folder.artifact_name(*a) for a in [("S1", "q95"), ("s2+m2n2", "q95"), ("S2+CANDI", "q95"),
                                                     ("S3+DYN_DSPOT", "dynamic"), ("s4-gate+dyn_rdspot+candi", "dynamic")]}
    assert names == {"s1_q95", "s2_m2n2_q95", "s2_candi_q95", "s3_dspot", "s4_candi_rdspot"}, names


def test_a_run_whose_scenarios_do_not_adapt_is_named_none():
    cfg = dataclasses.replace(ExperimentConfig(), run_group="g",
                              tta=dataclasses.replace(ExperimentConfig().tta, method="m2n2", enabled=True))
    assert run_folder.adapter_name(cfg, ["s1", "s3"]) == "none"
    assert run_folder.adapter_name(cfg, ["s1", "s2"]) == "m2n2"
    assert run_folder.row_artifact_name("S4", "CANDI", "rdspot") == "s4_candi_rdspot"
    assert run_folder.row_artifact_name("S3", "None", "R-DSPOT") == "s3_rdspot"
    assert run_folder.row_artifact_name("S1", "None", "Best F1") == "s1_best_f1"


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
    print("\nall run-group checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
