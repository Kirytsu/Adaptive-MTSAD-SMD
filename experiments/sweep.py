"""What will run (the header) and the seed x machine x model loop that runs it, collected
into one results table — the two things `run.py` prints/does around a sweep."""
from __future__ import annotations

import argparse
import dataclasses
import sys
import time
import traceback
from datetime import timedelta

import pandas as pd

from tsad.config import DEVICE, ExperimentConfig
from tsad.utils import print_runtime_info
from experiments import run_experiment
from experiments.cells.result import Scenario


def print_run_header(args: argparse.Namespace, cfg: ExperimentConfig, seeds: list[int]) -> None:
    print_runtime_info(DEVICE)
    print(f"Python exe : {sys.executable}")
    print(f"Preset     : {args.preset}")
    print(f"Dataset    : {cfg.data.dataset}")
    print(f"Machines   : {cfg.data.machines}")
    print(f"Scenarios  : {cfg.scenarios}")
    print(f"Models     : {[name for name, mc in cfg.models.items() if mc.enabled]}")
    if any(Scenario.parse(sc).adapts for sc in cfg.scenarios):
        print(f"TTA        : enabled={cfg.tta.enabled} method={cfg.tta.method} detrend={cfg.tta.detrend}")
    else:
        print("TTA        : none (scenarios do not adapt)")
    print(f"Seeds      : {seeds}")


def run_sweep(cfg: ExperimentConfig, seeds: list[int]) -> pd.DataFrame:
    all_results = []
    total = len(seeds) * len(cfg.data.machines) * sum(mc.enabled for mc in cfg.models.values())
    done, start = 0, time.monotonic()
    for seed in seeds:
        seed_cfg = dataclasses.replace(cfg, train=dataclasses.replace(cfg.train, seed=seed))
        for machine in seed_cfg.data.machines:
            for model_name, mc in seed_cfg.models.items():
                if not mc.enabled:
                    continue
                print(f"\n>>> RUNNING MODEL: {model_name.upper()} | MACHINE: {machine} | SEED: {seed}")
                try:
                    all_results.append(
                        run_experiment(seed_cfg, machine=machine, model_names=[model_name])
                    )
                except Exception as e:
                    print(f"  [ERROR] Failed to run {model_name} on {machine} at seed {seed}: {e}")
                    traceback.print_exc()
                done += 1
    return pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
