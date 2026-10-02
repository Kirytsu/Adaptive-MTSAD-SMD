"""
TTA Manager: dispatches per-executor adaptation strategies.

The strategies themselves (M2N2 / CANDI) handle their own
drift tracking through their `history` deque. No separate drift detector
is needed — and the previous ADWIN-based reset was actively regressive
(it re-seeded the strategy history with TRAINING scores on every detection,
undoing the very adaptation it was trying to protect).
"""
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
    gate_tau: float            # the frozen gate threshold (M2N2; S2 and S4-pred)


class TTAManager:
    """Owns one strategy per executor and dispatches `update()` calls."""

    def __init__(self, tta: TTAConfig, candi: CandiConfig, window: int,
                 calibration: dict[str, TTACalibration]):
        """`calibration` maps model name to its `TTACalibration`; an executor without an
        entry cannot be adapted."""
        self.tta = tta
        self.candi = candi
        self.window = int(window)
        self.calibration = calibration
        self.method = str(tta.method).lower()
        self.enabled = tta.enabled
        self._strategies = {}

    def summary(self, executor) -> str | None:
        strategy = self._strategies.get(executor.model_name)
        return strategy.summary() if strategy else None

    def reset(self) -> None:
        """Drop every strategy, so the next scenario starts with an empty history."""
        self._strategies.clear()

    def update(self, executor, x_batch: np.ndarray, scores: np.ndarray, external_mask: np.ndarray = None) -> TTAUpdateResult:
        """
        Coordinate the TTA update for one executor on one batch.

        external_mask, if provided (S3/S4 dynamic threshold), bypasses the
        strategy's own gating decision — see `TTAStrategy.update`. `scores` arrive already
        capped (`tsad.evaluation.cap_scores`); the manager does not cap them again.
        """
        n = len(scores)
        if not self.enabled or not getattr(executor, "is_adaptive", False):
            return TTAUpdateResult(total_count=n, update_mask=np.zeros(n, dtype=bool))

        strategy = self._get_strategy(executor)
        return strategy.update(executor, x_batch, scores, external_mask=external_mask)

    def _get_strategy(self, executor):
        name = executor.model_name
        if name not in self._strategies:
            self._strategies[name] = self._build_strategy(executor)
        return self._strategies[name]

    def _build_strategy(self, executor):
        """Strategies gate at the resolution the stream arrives in, so they calibrate on
        the per-timestep validation scores the caller prepared, not on training scores."""
        cal = self.calibration.get(executor.model_name)
        if cal is None:
            raise ValueError(
                f"{executor.model_name} has no per-timestep validation scores; the runner "
                "prepares them before any scenario runs."
            )

        kwargs = {"lr": float(self.tta.lr), "history_size": int(self.tta.history_len)}

        if self.method == "m2n2":
            return M2N2Strategy(cal.point_scores, threshold=cal.gate_tau, **kwargs)
        if self.method == "candi":
            # CANDI curates whole windows, so it sees window-mean scores even when the
            # detector reports per timestep, and the windows themselves for its latent
            # reference sets.
            val_scores = np.asarray(cal.scores, dtype=np.float64)
            if executor.score_resolution == ScoreResolution.TIMESTEP:
                val_scores = val_scores.reshape(-1, self.window).mean(axis=1)
            return CANDIStrategy(
                cal.point_scores, cfg=self.candi, detector=executor,
                val_inputs=cal.windows, val_scores=val_scores,
                **{**kwargs, "lr": float(self.candi.lr)},
            )
        raise ValueError(f"Unknown TTA method: {self.method}")
