"""Single CLI entry point for the anomaly-detection pipeline.

Flags: `experiments/cli.py`. Preset + `--set` resolution: `experiments/overrides.py`.
The seed x machine x model loop: `experiments/sweep.py`. Summary printing:
`tsad/reporting/tables.py`. Presets live in `tsad/configs/*.py`.

Examples:
    python run.py                                        # uses configs/thesis.py
    python run.py --preset thesis --scenario s1,s3 --machine 3-4
    python run.py --preset thesis --models lstm_ae,usad
    python run.py --set train.epochs=1 --set threshold.pot_init_quantile=0.95
"""
from __future__ import annotations

import sys

from tsad.config import RUNS_DIR
from tsad.reporting import print_summary
from tsad.utils import Logger
from experiments.cli import parse_args
from experiments.overrides import build_config
from experiments.sweep import print_run_header, run_sweep


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    seeds = ([int(s) for s in args.seeds.split(",") if s.strip()]
             if args.seeds else [cfg.train.seed])

    # Same Logger the per-run logs use, so the header/sweep/summary are tee'd too.
    group_dir = RUNS_DIR / cfg.run_group          # an empty group is runs/ itself
    group_dir.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    try:
        sys.stdout = Logger(group_dir / "run_log.txt")
        print_run_header(args, cfg, seeds)
        print_summary(run_sweep(cfg, seeds))
    finally:
        sys.stdout = original_stdout


if __name__ == "__main__":
    main()
