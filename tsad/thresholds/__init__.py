"""Threshold policies.

One module per policy, reached by name through the registry. The false-alarm target is
`ThresholdConfig.target_fpr`, not a module constant — see `base.py`.

    base.py      the interface
    gpd.py       the generalised Pareto fit POT and DSPOT share
    static.py    q99 and POT — calibrated once, frozen for the stream
    oracle.py    best_f1 — the labelled ceiling
    dspot.py     DSPOT — extreme value, drift removed
    ndt.py       NDT — nonparametric, with pruning
    registry.py  name -> policy
"""
from .base import ThresholdPolicy
from .registry import POLICIES, build_policy

__all__ = ["POLICIES", "ThresholdPolicy", "build_policy"]
