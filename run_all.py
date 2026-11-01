"""One-file run: edit the variables below, then `python run_all.py`.

Use `python run_all.py --arm candi` to run only one arm.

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
RUN_GROUP = "thesis_v3"         # folder under runs/; None keeps the preset's
SEEDS = [2023, 2024, 2025]
MACHINES = ["1-1", "1-2", "1-3", "1-4", "1-5", "1-6", "1-7", "1-8",
            "2-1", "2-2", "2-3", "2-4", "2-5", "2-6", "2-7", "2-8", "2-9",
            "3-1", "3-2", "3-3", "3-4", "3-5", "3-6", "3-7", "3-8", "3-9", "3-10", "3-11"]   # all 28 SMD machines
SET: dict = {}                        # overrides for every arm, e.g. {"train.epochs": 30}

ADAPTIVE_MODELS = ["mlp", "usad", "ae_lstm"]    # appended later, into the same folders

ARMS = [
    # adapter "m2n2" | "candi" | "none"; scenarios among s1, s2, s3, s4_gate; models; set = this arm's overrides;
    # seeds (optional) = the SEEDS this arm runs under, all of them when absent
    # done: dict(tta="none", scenarios=["s1", "s3"], models=["pca"], set={}, seeds=[SEEDS[0]]),   # deterministic: the seed changes nothing
    # done: dict(tta="none", scenarios=["s1", "s3"], models=["isolation_forest"], set={}),
    # done (RUN_GROUP "thesis"): none s1,s3 / m2n2 and candi s2,s4_gate on mlp and usad with threshold.dynamic=dspot
    # thesis_v2 stopped 2026-10-31 at CANDI 2/28 (adaptation broke behind dspot_recal); thesis_v3 (2026-10-31): dspot_recal
    # two triggers + S4 score check
    # thesis_v2 (2026-10-30): NDT dropped; the preset's dynamic thresholds are dspot and dspot_recal
    dict(tta="none", scenarios=["s1", "s3"], models=["mlp"], set={}, seeds=[SEEDS[0]]),
    dict(tta="m2n2", scenarios=["s2", "s4_gate"], models=["mlp"], set={}, seeds=[SEEDS[0]]),
    dict(tta="candi", scenarios=["s2", "s4_gate"], models=["mlp"], set={}, seeds=[SEEDS[0]]),
    # later: dict(tta="m2n2", scenarios=["s1", "s2", "s3", "s4_gate"], models=ADAPTIVE_MODELS, set={}),
    #        dict(tta="candi", scenarios=["s2", "s4_gate"], models=ADAPTIVE_MODELS, set={}),
]


def arm_config(arm: dict, seed: int):
    """The arm's `ExperimentConfig` for one seed: the preset with this file's variables folded in through the CLI's own
    resolver. Each seed has its own tree, `runs/<RUN_GROUP>/seed<N>/<dataset>/...`."""
    sets = {**SET, **arm["set"]}
    if RUN_GROUP is not None:
        sets["run_group"] = f"{RUN_GROUP}/seed{seed}"
    args = argparse.Namespace(
        preset=PRESET, scenario=",".join(arm["scenarios"]), machine=None, machines=",".join(MACHINES),
        models=",".join(arm["models"]), seed=seed, tta=arm["tta"], detrend=None, target_fpr=None,
        overrides=[f"{path}={value}" for path, value in sets.items()], seeds=None,
    )
    return args, build_config(args)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the configured thesis experiment arms.")
    parser.add_argument("--arm", choices=sorted({arm["tta"] for arm in ARMS}),
                        help="Run only the selected adapter arm.")
    selected_arms = ARMS
    args = parser.parse_args()
    if args.arm:
        selected_arms = [arm for arm in ARMS if arm["tta"] == args.arm]
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    try:
        sys.stdout = Logger(RUNS_DIR / "run_log.txt")
        for seed in SEEDS:
            for arm in selected_arms:
                if seed not in arm.get("seeds", SEEDS):
                    continue
                args, cfg = arm_config(arm, seed)
                print(f"\n{'#' * 70}\n# SEED {seed} | ARM: {arm['tta']} | scenarios {arm['scenarios']} | models {arm['models']}\n{'#' * 70}")
                print_run_header(args, cfg, [seed])
                print_summary(run_sweep(cfg, [seed]))
    finally:
        sys.stdout = original_stdout


if __name__ == "__main__":
    main()
