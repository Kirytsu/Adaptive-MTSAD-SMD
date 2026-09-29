"""
Single CLI entry point for the anomaly-detection pipeline.

Examples:
    python run.py                                        # uses configs/baseline.py
    python run.py --preset baseline --scenario s1
    python run.py --preset baseline --scenario s1,s3 --machine 3-4
    python run.py --preset baseline --models lstm_ae,usad
    python run.py --set train.epochs=1 --set threshold.ndt_pruning=0.05
    python run.py --set models.ae_lstm.params.hidden=64 --set scenarios=s1,s2

Presets live in `tsad/configs/*.py`; each module exposes a module-level
`cfg: ExperimentConfig`. CLI flags override the loaded preset via
`dataclasses.replace(...)` — no env vars, no JSON. `--set path=value` (repeatable) reaches
any config field by dotted path (`tsad/overrides.py`); the named flags are shortcuts over it,
and a `--set` given as well wins over them.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import sys
import traceback

import pandas as pd

from tsad.config import DEVICE, ExperimentConfig
from experiments import run_experiment
from tsad.overrides import OverrideError, apply_overrides
from tsad.thresholds.registry import is_quantile_name, quantile_name
from tsad.utils import print_runtime_info
from tsad.reporting import print_aggregate_tables, print_results_table


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Time-series anomaly detection benchmark runner.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--preset",
        default="baseline",
        help="Name of the preset under experiment/configs/ (without .py).",
    )
    p.add_argument(
        "--scenario",
        help="Comma-separated scenario list (e.g. 's1,s3'). Overrides cfg.scenarios.",
    )
    p.add_argument(
        "--machine",
        help="Single machine ID (e.g. '3-4'). Overrides cfg.data.machines.",
    )
    p.add_argument(
        "--machines",
        help="Comma-separated machine list. Overrides cfg.data.machines.",
    )
    p.add_argument(
        "--models",
        help="Comma-separated model list (e.g. 'lstm_ae,usad'). "
             "Restricts which entries of cfg.models are enabled.",
    )
    p.add_argument(
        "--seed",
        type=int,
        help="Override cfg.train.seed.",
    )
    p.add_argument(
        "--tta",
        help="Adaptation method for this run: m2n2 or candi (turns tta.enabled on), "
             "or none (turns it off).",
    )
    p.add_argument(
        "--detrend",
        choices=["on", "off"],
        help="Override cfg.tta.detrend — M2N2's test-time normalisation.",
    )
    p.add_argument(
        "--seeds",
        help="Comma-separated seeds to repeat the whole run under (e.g. '1,2,3'). "
             "Each seed writes its own run directory; every result row carries its seed.",
    )
    p.add_argument(
        "--target-fpr",
        type=float,
        help="Override cfg.threshold.target_fpr — the one false-alarm rate POT, DSPOT "
             "and the plain quantile all derive their risk from. Any 'qNN' entry in "
             "cfg.threshold.static is renamed to match (e.g. q99 -> q99.5 at 0.005), so "
             "a stale name doesn't have to be edited by hand.",
    )
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="Override any config field by dotted path, e.g. threshold.ndt_pruning=0.05 or "
             "models.ae_lstm.params.hidden=64. Repeatable; lists are comma-separated "
             "(scenarios=s1,s3). An unknown path or a bad value stops the run.",
    )
    return p.parse_args()


def _load_preset(name: str) -> ExperimentConfig:
    try:
        mod = importlib.import_module(f"tsad.configs.{name}")
    except ImportError as e:
        raise SystemExit(f"Could not load preset '{name}': {e}") from e
    cfg = getattr(mod, "cfg", None)
    if not isinstance(cfg, ExperimentConfig):
        raise SystemExit(
            f"Preset '{name}' must define a module-level `cfg: ExperimentConfig`."
        )
    return cfg


def _apply_overrides(cfg: ExperimentConfig, args: argparse.Namespace) -> ExperimentConfig:
    """Apply CLI flags to the loaded preset, returning a new ExperimentConfig."""
    sets = []  # path=value, through the same walker as --set; --set entries go last and win

    # data.machines: --machine takes precedence over --machines.
    if args.machine:
        sets.append(f"data.machines={args.machine}")
    elif args.machines:
        sets.append(f"data.machines={args.machines}")
    if args.scenario:
        sets.append(f"scenarios={args.scenario}")

    # tta method / detrending
    if args.tta:
        method = args.tta.strip().lower()
        if method == "none":
            sets.append("tta.enabled=false")
        elif method in ("m2n2", "candi"):
            sets += [f"tta.method={method}", "tta.enabled=true"]
        else:
            raise SystemExit(f"--tta must be m2n2, candi or none, got {args.tta!r}")
    if args.detrend:
        sets.append(f"tta.detrend={args.detrend == 'on'}")

    # train.seed — --seeds repeats the run, so it is applied per repetition, not here.
    if args.seed is not None:
        sets.append(f"train.seed={args.seed}")

    # target_fpr — rename any "qNN" static entry to match, so build_policy's own
    # mismatch check (tsad/thresholds/registry.py) doesn't reject the preset's old name.
    if args.target_fpr is not None:
        q_name = quantile_name(args.target_fpr)
        renamed = [q_name if is_quantile_name(s) else s for s in cfg.threshold.static]
        sets += [f"threshold.target_fpr={args.target_fpr}", f"threshold.static={','.join(renamed)}"]

    # models — restrict by disabling everything not in the list, leaving params untouched.
    # Done before the overrides so `--set models.<name>.enabled=true` can add one back.
    if args.models:
        # Names are resolved through the detector registry, so its aliases (lstm_ae,
        # lstm_ae, if) work on the command line as well as in a preset.
        from tsad.detectors.registry import resolve
        wanted = {resolve(m.strip()) for m in args.models.split(",") if m.strip()}
        new_models = {
            name: dataclasses.replace(mc, enabled=(name.lower() in wanted))
            for name, mc in cfg.models.items()
        }
        cfg = dataclasses.replace(cfg, models=new_models)

    try:
        cfg = apply_overrides(cfg, sets + args.overrides)
    except OverrideError as e:
        raise SystemExit(f"Bad override: {e}") from e

    return cfg


def main() -> None:
    args = _parse_args()
    cfg = _apply_overrides(_load_preset(args.preset), args)

    print_runtime_info(DEVICE)
    print(f"Python exe : {sys.executable}")
    print(f"Preset     : {args.preset}")
    print(f"Dataset    : {cfg.data.dataset}")
    print(f"Machines   : {cfg.data.machines}")
    print(f"Scenarios  : {cfg.scenarios}")
    print(f"Models     : {[name for name, mc in cfg.models.items() if mc.enabled]}")
    print(f"TTA        : enabled={cfg.tta.enabled} method={cfg.tta.method} detrend={cfg.tta.detrend}")

    seeds = ([int(s) for s in args.seeds.split(",") if s.strip()]
             if args.seeds else [cfg.train.seed])
    print(f"Seeds      : {seeds}")

    all_results = []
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

    if all_results:
        df = pd.concat(all_results, ignore_index=True)
        print("\n" + "=" * 60)
        print("EXPERIMENT SUMMARY")
        print("=" * 60)
        print_results_table(df)
        print("\n" + "=" * 60)
        print("AGGREGATION")
        print("=" * 60)
        print_aggregate_tables(df)
        print("\nAll detailed metrics and plots are saved in their respective /runs subfolders.")
    else:
        print("\n[!] No experiments were successfully executed.")


if __name__ == "__main__":
    main()
