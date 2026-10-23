"""The run directory: where one experiment's files go, and the config it ran under."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path

from tsad.config import RUNS_DIR, ExperimentConfig


def artifact_name(scenario_label: str, threshold_method: str) -> str:
    """The flat folder of one result inside its model's folder: `<scenario>[_<adapter>]_<threshold>`, lowercased.
    `S1`/`q95` -> `s1_q95`; `S2+M2N2`/`q95` -> `s2_m2n2_q95`; `S3+DYN_DSPOT` -> `s3_dspot`; `S4-GATE+DYN_NDT+CANDI` -> `s4_candi_ndt`.
    The adapter is part of the name, so one folder holds every adapter's cells and the frozen S1/S3 exist once."""
    parts = scenario_label.lower().replace(" ", "").split("+")
    scenario = parts[0].replace("-gate", "")
    dynamic = [p[len("dyn_"):] for p in parts[1:] if p.startswith("dyn_")]
    adapter = [p for p in parts[1:] if not p.startswith("dyn_")]
    threshold = [] if threshold_method.lower() == "dynamic" else [threshold_method.lower().replace(" ", "_")]
    return "_".join([scenario, *adapter, *dynamic, *threshold])


class RunFolder:
    """`runs/[<run_group>/]<dataset>/<machine>/<sorted_model_tag>/`: one folder per machine and model, holding every
    adapter's results (`s1_q95`, `s2_m2n2_q95`, `s2_candi_q95`, ... beside one `metrics.csv`). A run is one adapter's:
    its resolved config and log are `config_<adapter>.json` and `run_log_<adapter>.txt` (`none` without adaptation)."""

    def __init__(self, dataset: str, machine: str, model_names: list, cfg: ExperimentConfig):
        model_tag = "_".join(sorted(m.lower() for m in model_names))
        self.machine_dir = RUNS_DIR / cfg.run_group / dataset / machine   # an empty group adds nothing
        self.path = self.machine_dir / model_tag
        self.adapter = cfg.tta.method.lower() if cfg.tta.enabled else "none"
        self.path.mkdir(parents=True, exist_ok=True)

        # Persist the resolved config alongside metrics for reproducibility.
        with open(self.path / f"config_{self.adapter}.json", "w") as f:
            json.dump(_serialise(cfg), f, indent=4, default=str)

    @property
    def log_file(self) -> Path:
        return self.path / f"run_log_{self.adapter}.txt"

    @property
    def metrics_file(self) -> Path:
        return self.path / "metrics.csv"

    def raw_scores_file(self, scenario: str, model_name: str) -> Path:
        return self.path / f"raw_scores_{scenario}_{model_name}.npz"

    def fresh_artifact_dir(self, scenario_label: str, threshold_method: str) -> Path:
        """An empty `artifact_name` folder, wiped first so stale plots from a previous run never linger."""
        art_dir = self.path / artifact_name(scenario_label, threshold_method)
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
