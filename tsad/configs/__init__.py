"""Preset loading: each module under `tsad/configs/*.py` exposes a module-level
`cfg: ExperimentConfig`; `load_preset` imports it by name."""
from __future__ import annotations

import importlib

from tsad.config import ExperimentConfig


def load_preset(name: str) -> ExperimentConfig:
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
