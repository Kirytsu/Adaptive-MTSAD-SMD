"""One-file run: edit the variables below, then `python run_all.py`.

Use `python run_all.py --arm candi` to run only one arm.

`MAIN_SEED` runs on every machine. The other `SEEDS` are the seed check: they run only on
`SEED_CHECK_MACHINES`, and PCA is left out of them, since its fit draws no random numbers.

The run is a list of ARMS, one per adapter. Each arm runs its own scenarios on its own models and writes into the same
folder per machine and model (`runs/<RUN_GROUP>/SMD/<machine>/<model>/`), so the frozen cells (S1, S3), which do not
depend on the adapter, belong in one arm only; the other arms list just the cells that adapt.

`PRESET` supplies every value not named here (`tsad/configs/<PRESET>.py`). `SET` and an arm's `set` override any field
by its dotted path, as `--set` does (`threshold.gate_risk=0.05` is `"threshold.gate_risk": 0.05`).
"""
from __future__ import annotations

import argparse
import sys

from experiments.overrides import build_config
from experiments.sweep import print_run_header, run_sweep
from tsad.config import RUNS_DIR
from tsad.reporting import print_summary
from tsad.utils import Logger

PRESET = "thesis"
RUN_GROUP = "thesis"            # folder under runs/; None keeps the preset's
MAIN_SEED = 2023
SEEDS = [2023, 2024, 2025]   # MAIN_SEED runs all 28 machines; 2024 and 2025 run SEED_CHECK_MACHINES
MACHINES = ["1-1", "1-2", "1-3", "1-4", "1-5", "1-6", "1-7", "1-8",
            "2-1", "2-2", "2-3", "2-4", "2-5", "2-6", "2-7", "2-8", "2-9",
            "3-1", "3-2", "3-3", "3-4", "3-5", "3-6", "3-7", "3-8", "3-9", "3-10", "3-11"]   # all 28 SMD machines
SEED_CHECK_MACHINES = ["1-1", "1-3", "2-8", "2-7", "3-4"]   # one per kind of feature shift, and 3-4 with the most score-shifted days
SET: dict = {}                        # overrides for every arm, e.g. {"train.epochs": 30}

ADAPTIVE_MODELS = ["mlp", "usad"]

ARMS = [
    # adapter "m2n2" | "candi" | "none"; scenarios among s1, s2, s3, s4_gate; models; set = this arm's overrides;
    # seeds (optional) = the SEEDS this arm runs under, all of them when absent
    dict(tta="none", scenarios=["s1", "s3"], models=["pca"], set={}, seeds=[MAIN_SEED]),
    dict(tta="none", scenarios=["s1", "s3"], models=["isolation_forest"] + ADAPTIVE_MODELS, set={}),
    dict(tta="m2n2", scenarios=["s2", "s4_gate"], models=ADAPTIVE_MODELS, set={}),
    dict(tta="candi", scenarios=["s2", "s4_gate"], models=ADAPTIVE_MODELS, set={}),
]


def arm_config(arm: dict, seed: int):
    """The arm's `ExperimentConfig` for one seed: the preset with this file's variables folded in through the CLI's own
    resolver. Each seed has its own tree, `runs/<RUN_GROUP>/seed<N>/<dataset>/...`. The main seed runs `MACHINES`, every
    other seed `SEED_CHECK_MACHINES`."""
    sets = {**SET, **arm["set"]}
    if RUN_GROUP is not None:
        sets["run_group"] = f"{RUN_GROUP}/seed{seed}"
    args = argparse.Namespace(
        preset=PRESET, scenario=",".join(arm["scenarios"]), machine=None,
        machines=",".join(MACHINES if seed == MAIN_SEED else SEED_CHECK_MACHINES),
        models=",".join(arm["models"]), seed=seed, tta=arm["tta"], detrend=None, target_fpr=None,
        overrides=[f"{path}={value}" for path, value in sets.items()], seeds=None,
    )
    return args, build_config(args)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the configured experiment arms.")
    parser.add_argument("--arm", choices=sorted({arm["tta"] for arm in ARMS}),
                        help="Run only the selected adapter arm.")
    parser.add_argument("--seed", type=int, action="append",
                        help="Run only the selected seed(s); repeatable (default: all configured SEEDS).")
    selected_arms = ARMS
    args = parser.parse_args()
    if args.arm:
        selected_arms = [arm for arm in ARMS if arm["tta"] == args.arm]
    run_seeds = args.seed if args.seed else SEEDS
    group_dir = RUNS_DIR / (RUN_GROUP or "")      # the whole run's log, beside its seed folders
    group_dir.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    try:
        sys.stdout = Logger(group_dir / "run_log.txt")
        for seed in run_seeds:
            for arm in selected_arms:
                if seed not in arm.get("seeds", run_seeds):
                    continue
                args, cfg = arm_config(arm, seed)
                print(f"\n{'#' * 70}\n# SEED {seed} | ARM: {arm['tta']} | scenarios {arm['scenarios']} | models {arm['models']}\n{'#' * 70}")
                print_run_header(args, cfg, [seed])
                print_summary(run_sweep(cfg, [seed]))
    finally:
        sys.stdout = original_stdout


if __name__ == "__main__":
    main()
