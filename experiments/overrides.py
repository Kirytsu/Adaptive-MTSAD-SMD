"""CLI-to-config glue: loads the named preset and folds `run.py`'s named flags into
dotted-path `--set` entries, so every flag (named or `--set`) is applied through the one
walker in `tsad/overrides.py`. Named-flag entries are built first and the user's own
`--set` entries are appended last, so an explicit `--set` always wins over a named flag."""
from __future__ import annotations

import argparse

from tsad.config import ExperimentConfig
from tsad.configs import load_preset
from tsad.overrides import OverrideError, apply_overrides


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    cfg = load_preset(args.preset)
    sets = []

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
            if method == "candi":
                # CANDI has no detrender; the TTA manager refuses a CANDI config that asks for one.
                sets.append("tta.detrend=false")
        else:
            raise SystemExit(f"--tta must be m2n2, candi or none, got {args.tta!r}")
    if args.detrend:
        sets.append(f"tta.detrend={args.detrend == 'on'}")

    # train.seed — --seeds repeats the run, so it is applied per repetition, not here.
    if args.seed is not None:
        sets.append(f"train.seed={args.seed}")

    if args.target_fpr is not None:
        sets.append(f"threshold.target_fpr={args.target_fpr}")

    # models — one enabled= set per entry, resolved through the detector registry so its
    # aliases work on the command line as well as in a preset.
    if args.models:
        from tsad.detectors.registry import resolve
        wanted = {resolve(m.strip()) for m in args.models.split(",") if m.strip()}
        for name in cfg.models:
            sets.append(f"models.{name}.enabled={name.lower() in wanted}")

    try:
        return apply_overrides(cfg, sets + args.overrides)
    except OverrideError as e:
        raise SystemExit(f"Bad override: {e}") from e
