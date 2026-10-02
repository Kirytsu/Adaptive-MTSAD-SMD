"""Test-time adaptation: the strategies, the trend estimate, and the manager.

    base.py      the strategy interface and its update result
    detrend.py   the trend estimate M2N2 subtracts before reconstruction
    m2n2.py      frozen-threshold gating, point-level
    candi.py     FPM gating against validation reference sets
    manager.py   builds the strategy a detector adapts under
"""
from .base import TTAStrategy, TTAUpdateResult
from .candi import CANDIStrategy
from .detrend import Detrender
from .m2n2 import M2N2Strategy
from .manager import TTACalibration, TTAManager

__all__ = [
    "CANDIStrategy", "Detrender", "M2N2Strategy",
    "TTACalibration", "TTAManager", "TTAStrategy", "TTAUpdateResult",
]
