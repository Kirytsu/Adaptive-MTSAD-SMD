"""Argument definition for `run.py`. Pure CLI surface — `experiments/overrides.py` turns
the parsed flags into an `ExperimentConfig`."""
from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Time-series anomaly detection benchmark runner.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--preset",
        default="thesis",
        help="Name of the preset under tsad/configs/ (without .py).",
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
        help="Override cfg.tta.detrend — M2N2's test-time normalisation. "
             "--tta candi turns it off, since CANDI has no detrender.",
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
             "and the plain quantile all derive their risk from. The 'quantile' policy "
             "names itself from it (q99 at 0.01, q99.5 at 0.005).",
    )
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="Override any config field by dotted path, e.g. threshold.pot_init_quantile=0.95 or "
             "models.ae_lstm.params.hidden=64. Repeatable; lists are comma-separated "
             "(scenarios=s1,s3). An unknown path or a bad value stops the run.",
    )
    return p.parse_args()
