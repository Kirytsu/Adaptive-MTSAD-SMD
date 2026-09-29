"""Threshold policy registry: a name maps to a policy class.

Adding a policy means adding one entry here and one module beside it — the same shape as
`tsad/detectors/registry.py`. A name that is not here raises; nothing falls back.
"""
from __future__ import annotations

import re

from tsad.config import ThresholdConfig

from .base import ThresholdPolicy
from .dspot import DspotPolicy
from .ndt import NdtPolicy
from .oracle import OraclePolicy
from .static import PotPolicy, QuantilePolicy

POLICIES: dict[str, type[ThresholdPolicy]] = {
    "quantile": QuantilePolicy,
    "pot": PotPolicy,
    "best_f1": OraclePolicy,
    "dspot": DspotPolicy,
    "ndt": NdtPolicy,
}

# A static config name like "q99" is a claim about `cfg.target_fpr`, checked at build
# time rather than baked in at import time: `target_fpr` lives on `ThresholdConfig` now
# (one number, threaded through every risk-based policy), so the same name must resolve
# to whatever quantile that run's `target_fpr` actually implies — a stale "q99" left over
# from a changed `target_fpr` must fail loudly, not quietly mean a different quantile.
_Q_NAME = re.compile(r"^q(\d+(?:\.\d+)?)$")


def _implied_quantile(target_fpr: float) -> float:
    return round((1.0 - target_fpr) * 100, 6)


def quantile_name(target_fpr: float) -> str:
    """The static config name that matches `target_fpr`: 0.01 -> "q99", 0.005 -> "q99.5"."""
    return f"q{_implied_quantile(target_fpr):g}"


def is_quantile_name(name: str) -> bool:
    return _Q_NAME.match(str(name).strip().lower()) is not None


def build_policy(name: str, cfg: ThresholdConfig) -> ThresholdPolicy:
    """Construct a threshold policy by name from the threshold config, or raise."""
    key = str(name).strip().lower()

    match = _Q_NAME.match(key)
    if match:
        implied = float(match.group(1))
        expected = _implied_quantile(cfg.target_fpr)
        if abs(implied - expected) > 1e-6:
            raise ValueError(
                f"Threshold name {name!r} implies target_fpr={100 - implied:g}%, but "
                f"cfg.target_fpr={cfg.target_fpr} implies q{expected:g} — rename the "
                "config entry or change target_fpr, don't let a stale name drift from it."
            )
        return QuantilePolicy(cfg)

    if key not in POLICIES:
        raise ValueError(f"Unknown threshold policy {name!r}. Known: {sorted(POLICIES)} or q<NN>")
    return POLICIES[key](cfg)
