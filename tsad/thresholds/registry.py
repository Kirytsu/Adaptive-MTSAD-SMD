"""Threshold policy registry: a name maps to a policy class.

Adding a policy means adding one entry here and one module beside it — the same shape as
`tsad/detectors/registry.py`. A name that is not here raises; nothing falls back.
"""
from __future__ import annotations

from tsad.config import ThresholdConfig

from .base import (  # noqa: F401  (quantile_name and is_quantile_name are re-exported)
    ThresholdPolicy,
    implied_quantile,
    is_quantile_name,
    parse_quantile_name,
    quantile_name,
)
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


def build_policy(name: str, cfg: ThresholdConfig) -> ThresholdPolicy:
    """Construct a threshold policy by name from the threshold config, or raise."""
    key = str(name).strip().lower()

    implied = parse_quantile_name(key)
    if implied is not None:
        expected = implied_quantile(cfg.target_fpr)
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
