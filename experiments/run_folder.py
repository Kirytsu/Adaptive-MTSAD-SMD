"""The run directory: where one experiment's files go, and the config it ran under."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from experiments.cells.result import Scenario
from tsad.config import RUNS_DIR, ExperimentConfig
from tsad.thresholds.base import display_name


def artifact_name(scenario_label: str, threshold_method: str) -> str:
    """The flat folder of one result inside its model's folder: `<scenario>[_<adapter>]_<threshold>`, lowercased.
    `S1`/`q95` -> `s1_q95`; `S2+M2N2`/`q95` -> `s2_m2n2_q95`; `S3+DYN_DSPOT` -> `s3_dspot`; `S4-GATE+DYN_RDSPOT+CANDI` -> `s4_candi_rdspot`.
    The adapter is part of the name, so one folder holds every adapter's cells and the frozen S1/S3 exist once."""
    parts = scenario_label.lower().replace(" ", "").split("+")
    scenario = parts[0].replace("-gate", "")
    dynamic = [p[len("dyn_"):] for p in parts[1:] if p.startswith("dyn_")]
    adapter = [p for p in parts[1:] if not p.startswith("dyn_")]
    threshold = [] if threshold_method.lower() == "dynamic" else [threshold_method.lower().replace(" ", "_")]
    return "_".join([scenario, *adapter, *dynamic, *threshold])


def split_label(scenario_label: str) -> tuple[str, str, str]:
    """A cell label's parts as the metrics columns show them: `S2+M2N2` -> ("S2", "M2N2", ""), `S3+DYN_RDSPOT` ->
    ("S3", "None", "rdspot"), `S4-GATE+DYN_RDSPOT+CANDI` -> ("S4", "CANDI", "rdspot"). The last is the dynamic policy's name, "" if none."""
    base, *parts = scenario_label.upper().replace(" ", "").split("+")
    dynamic = next((p[len("DYN_"):].lower() for p in parts if p.startswith("DYN_")), "")
    adapter = next((p for p in parts if not p.startswith("DYN_")), "None")
    return base.replace("-GATE", ""), adapter, dynamic


def row_artifact_name(scenario: str, tta: str, threshold: str) -> str:
    """The artifact folder of a metrics row from its `Scenario`, `TTA` and `Threshold` values (`S2`, `M2N2`, `q95` ->
    `s2_m2n2_q95`; `S3`, `None`, `R-DSPOT` -> `s3_rdspot`)."""
    adapter = [] if tta == "None" else [tta.lower()]
    return "_".join([scenario.lower(), *adapter, threshold.lower().replace("-", "").replace(" ", "_")])


_STATIC_KIND = {"Best F1": "Oracle"}


def normalise_legacy_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows saved before the `TTA` column (`Scenario` as the cell label, `Threshold` "dynamic" for a streaming policy,
    `Threshold type` Adaptive/Unsupervised) in the current form. A table that already has `TTA` is returned as is."""
    if "TTA" in df.columns:
        return df
    df = df.copy()
    parts = df["Scenario"].map(split_label)
    df["Scenario"] = parts.map(lambda p: p[0])
    df.insert(df.columns.get_loc("Scenario") + 1, "TTA", parts.map(lambda p: p[1]))
    threshold = [display_name(p[2]) if p[2] else display_name(t) for p, t in zip(parts, df["Threshold"])]
    df["Threshold type"] = ["Dynamic" if p[2] else _STATIC_KIND.get(t, "Static") for p, t in zip(parts, threshold)]
    df["Threshold"] = threshold
    return df


def read_metrics(path) -> pd.DataFrame:
    """A `metrics.csv` in the current form. "None" in `TTA` is a value, not a missing cell, so only empty cells and "nan"
    are read as missing (pandas' defaults would turn "None" into NaN)."""
    return normalise_legacy_rows(pd.read_csv(path, keep_default_na=False, na_values=["", "nan", "NaN"]))


def adapter_name(cfg: ExperimentConfig, scenarios=None) -> str:
    """The adapter a run is named by: its TTA method, or `none` when adaptation is off or no scenario of the run adapts."""
    adapts = cfg.tta.enabled and (scenarios is None or any(Scenario.parse(s).adapts for s in scenarios))
    return cfg.tta.method.lower() if adapts else "none"


class RunFolder:
    """`runs/[<run_group>/]<dataset>/<machine>/<sorted_model_tag>/`: one folder per machine and model, holding every
    adapter's results (`s1_q95`, `s2_m2n2_q95`, `s2_candi_q95`, ... beside one `metrics.csv`). A run is one adapter's:
    its resolved config and log are `config_<adapter>.json` and `run_log_<adapter>.txt` (`none` without adaptation)."""

    def __init__(self, dataset: str, machine: str, model_names: list, cfg: ExperimentConfig, scenarios=None):
        model_tag = "_".join(sorted(m.lower() for m in model_names))
        self.machine_dir = RUNS_DIR / cfg.run_group / dataset / machine   # an empty group adds nothing
        self.path = self.machine_dir / model_tag
        self.adapter = adapter_name(cfg, scenarios)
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
