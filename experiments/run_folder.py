"""The run directory: where one experiment's files go, and the config it ran under."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path

from tsad.config import RUNS_DIR, ExperimentConfig


class RunFolder:
    """`runs/[<run_group>/]<dataset>/<machine>/<sorted_model_tag>[/<tta_method>][/detrend]`,
    created on construction with the resolved `config.json` written beside the results."""

    def __init__(self, dataset: str, machine: str, model_names: list, cfg: ExperimentConfig):
        model_tag = "_".join(sorted(m.lower() for m in model_names))
        path = RUNS_DIR / cfg.run_group / dataset / machine / model_tag   # an empty group adds nothing
        if cfg.tta.enabled:
            path = path / cfg.tta.method.lower()
        # Detrending changes the numbers, so it must not share a directory with a run
        # that had it off.
        if cfg.tta.detrend:
            path = path / "detrend"
        path.mkdir(parents=True, exist_ok=True)
        self.path = path

        # Persist the resolved config alongside metrics for reproducibility.
        with open(path / "config.json", "w") as f:
            json.dump(_serialise(cfg), f, indent=4, default=str)

    @property
    def log_file(self) -> Path:
        return self.path / "run_log.txt"

    @property
    def metrics_file(self) -> Path:
        return self.path / "metrics.csv"

    def raw_scores_file(self, scenario: str, model_name: str) -> Path:
        return self.path / f"raw_scores_{scenario}_{model_name}.npz"

    def fresh_artifact_dir(self, scenario: str, model_name: str, threshold_method: str) -> Path:
        """A flat, empty `<scenario>_<model>_<threshold>` folder (flat avoids Windows
        MAX_PATH). Wiped first so stale plots from a previous run never linger."""
        art_dir = self.path / (
            f"{scenario.lower()}_{model_name}_{threshold_method}".lower().replace(" ", "_")
        )
        if art_dir.exists():
            shutil.rmtree(art_dir)
        os.makedirs(art_dir, exist_ok=True)
        return art_dir


def _serialise(cfg: ExperimentConfig) -> dict:
    """asdict(cfg) but converts Path objects to strings."""
    def _walk(v):
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, dict):
            return {k: _walk(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [_walk(x) for x in v]
        return v
    return _walk(asdict(cfg))
