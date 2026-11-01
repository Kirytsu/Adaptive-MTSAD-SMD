"""
TTA Manager: dispatches per-detector adaptation strategies.

The strategies themselves (M2N2 / CANDI) decide what to learn from and own the
optimizer. No separate drift detector is needed — the previous ADWIN-based reset
was actively regressive (it re-seeded the strategy with TRAINING scores on every
detection, undoing the very adaptation it was trying to protect).
"""
import dataclasses
from dataclasses import dataclass

import numpy as np

from tsad.config import CandiConfig, TTAConfig
from .base import TTAUpdateResult
from .m2n2 import M2N2Strategy
from .candi import CANDIStrategy
from tsad.detectors.base import ScoreResolution


@dataclass(frozen=True)
class TTACalibration:
    """What one adaptive detector's strategy is built from, prepared by the caller from the
    held-out validation split."""
    point_scores: np.ndarray   # per-timestep validation scores, capped
    windows: np.ndarray        # validation windows (CANDI's latent reference sets)
    scores: np.ndarray         # the detector's own validation scores, at its own resolution
    gate_tau: float            # the frozen gate threshold (M2N2's gate in S2)
    # CANDI curates on its own threshold (the (100 - anomaly_ratio)th percentile of validation scores). When set, `gate_tau`
    # (window-mean scale) replaces it: S2 with one stream per static threshold.
    gate_replaces_curation: bool = False


class TTAManager:
    """Owns one strategy per detector and dispatches `update()` calls."""

    def __init__(self, tta: TTAConfig, candi: CandiConfig, window: int,
                 calibration: dict[str, TTACalibration]):
        """`calibration` maps model name to its `TTACalibration`; a detector without an
        entry cannot be adapted."""
        self.tta = tta
        self.candi = candi
        self.window = int(window)
        self.calibration = calibration
        self.method = str(tta.method).lower()
        self.enabled = tta.enabled
        if self.enabled and self.method == "candi" and tta.detrend:
            raise ValueError(
                "CANDI has no trend estimate (`reference/CANDI/tta/candi/adapter_candi.py` never "
                "builds a Detrender); set tta.detrend=False, or the stream would feed one anyway.")
        self._strategies = {}

    @property
    def detrend_gated(self) -> bool:
        """Whether the trend takes only the positions the gate passed (`tta.detrend_gated`)."""
        return bool(self.enabled and self.tta.detrend and self.tta.detrend_gated)

    def gate(self, detector, scores: np.ndarray, external_mask: np.ndarray = None) -> np.ndarray:
        """The positions of a batch the update would learn from: the external mask when one is given (S4-gate), else
        the strategy's own gate on `scores`. The same decision `update` makes, asked for before the trend is folded."""
        if external_mask is not None:
            return np.asarray(external_mask, dtype=bool)
        mask, _ = self._get_strategy(detector).select(np.asarray(scores, dtype=np.float32))
        return np.asarray(mask, dtype=bool)

    @property
    def observe_after_score(self) -> bool:
        """Whether a batch is scored before its statistics enter the trend estimate (CANDI's
        predictor order, `predictor.py:78-84`) or after (M2N2's, `Exp/MLP.py:196`)."""
        return self.tta.protocol == "candi"

    def summary(self, detector) -> str | None:
        strategy = self._strategies.get(detector.model_name)
        return strategy.summary() if strategy else None

    def reset(self) -> None:
        """Drop every strategy, so the next scenario starts fresh."""
        self._strategies.clear()

    def prepare(self, detector) -> None:
        """Build the detector's strategy now, before the stream starts. CANDI attaches its side
        networks in the constructor, and the reference does that before scoring batch 0
        (`predictor.py:55-67`); building on the first update would score that batch without them."""
        if self.enabled and getattr(detector, "is_adaptive", False):
            self._get_strategy(detector)

    def update(self, detector, x_batch: np.ndarray, scores: np.ndarray, external_mask: np.ndarray = None,
               clip_factor: float = 1.0) -> TTAUpdateResult:
        """
        Coordinate the TTA update for one detector on one batch.

        external_mask, if provided (S4-gate's dynamic threshold), bypasses the
        strategy's own gating decision — see `TTAStrategy.update`. `scores` arrive already
        capped (`tsad.evaluation.cap_scores`); the manager does not cap them again. `clip_factor` multiplies the
        update's gradient-norm limit (`tta.clip_scale == "level"`: the cell passes current level / start level).
        """
        n = len(scores)
        if not self.enabled or not getattr(detector, "is_adaptive", False):
            return TTAUpdateResult(total_count=n, update_mask=np.zeros(n, dtype=bool))

        strategy = self._get_strategy(detector)
        return strategy.update(detector, x_batch, scores, external_mask=external_mask, clip_factor=clip_factor)

    def forget_momentum(self, detector) -> None:
        """Clear the optimizer's momentum, after the detector was rolled back to a checkpoint: the momentum carries the
        direction of the updates being undone."""
        strategy = self._strategies.get(detector.model_name)
        if strategy is not None:
            strategy.optimizer_for(detector).state.clear()

    def _get_strategy(self, detector):
        name = detector.model_name
        if name not in self._strategies:
            self._strategies[name] = self._build_strategy(detector)
        return self._strategies[name]

    def _build_strategy(self, detector):
        """Strategies gate at the resolution the stream arrives in, so they calibrate on
        the per-timestep validation scores the caller prepared, not on training scores."""
        cal = self.calibration.get(detector.model_name)
        if cal is None:
            raise ValueError(
                f"{detector.model_name} has no per-timestep validation scores; the runner "
                "prepares them before any scenario runs."
            )

        kwargs = {"lr": float(self.tta.lr)}

        if self.method == "m2n2":
            if self.tta.protocol == "candi":
                # `reference/CANDI/config.py:90-98`; weight decay is the one CANDI section value.
                kwargs |= {"momentum": 0.9, "nesterov": True,
                           "weight_decay": self.candi.weight_decay,
                           "grad_clip": self.candi.grad_clip}
            return M2N2Strategy(cal.point_scores, threshold=cal.gate_tau, **kwargs)
        if self.method == "candi":
            # CANDI curates whole windows, so it sees window-mean scores even when the
            # detector reports per timestep, and the windows themselves for its latent
            # reference sets.
            val_scores = np.asarray(cal.scores, dtype=np.float64)
            if detector.score_resolution == ScoreResolution.TIMESTEP:
                val_scores = val_scores.reshape(-1, self.window).mean(axis=1)
            candi = (dataclasses.replace(self.candi, use_fpm=False)
                     if detector.model_name in self.candi.fpm_off_for else self.candi)
            return CANDIStrategy(
                cal.point_scores, cfg=candi, detector=detector,
                val_inputs=cal.windows, val_scores=val_scores,
                **{**kwargs, "lr": float(self.candi.lr)},
                **({"threshold": cal.gate_tau} if cal.gate_replaces_curation else {}),
            )
        raise ValueError(f"Unknown TTA method: {self.method}")
