"""
TTA Manager: dispatches per-executor adaptation strategies.

The strategies themselves (M2N2 / CANDI) handle their own
drift tracking through their `history` deque. No separate drift detector
is needed — and the previous ADWIN-based reset was actively regressive
(it re-seeded the strategy history with TRAINING scores on every detection,
undoing the very adaptation it was trying to protect).
"""
import numpy as np
from .base import TTAUpdateResult
from .m2n2 import M2N2Strategy
from .candi import CANDIStrategy
from tsad.detectors.base import ScoreResolution


class TTAManager:
    """Owns one strategy per executor and dispatches `update()` calls."""

    def __init__(self, ctx, method: str = "m2n2", enabled: bool = True):
        self.ctx = ctx
        self.method = str(method).lower()
        self.enabled = enabled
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
        strategy's own gating decision — see `TTAStrategy.update`.
        """
        n = len(scores)
        if not self.enabled or not getattr(executor, "is_adaptive", False):
            return TTAUpdateResult(total_count=n, update_mask=np.zeros(n, dtype=bool))

        if not np.all(np.isfinite(scores)):
            # 1e6: this project's cap for an infinite score (no reference value)
            scores = np.nan_to_num(scores, nan=0.0, posinf=1e6, neginf=0.0)

        strategy = self._get_strategy(executor)
        return strategy.update(executor, x_batch, scores, external_mask=external_mask)

    def _get_strategy(self, executor):
        name = executor.model_name
        if name not in self._strategies:
            self._strategies[name] = self._build_strategy(executor)
        return self._strategies[name]

    def _build_strategy(self, executor):
        """Strategies gate at the resolution the stream arrives in, so they calibrate on
        the per-timestep validation scores the runner prepared, not on training scores."""
        calibration = getattr(executor, "point_scores_val", None)
        if calibration is None:
            raise ValueError(
                f"{executor.model_name} has no per-timestep validation scores; the runner "
                "prepares them before any scenario runs."
            )

        kwargs = {
            "lr": float(self.ctx.cfg.tta.lr),
            "history_size": int(self.ctx.cfg.tta.history_len),
        }

        if self.method == "m2n2":
            return M2N2Strategy(calibration, threshold=executor.gate_threshold, **kwargs)
        if self.method == "candi":
            # CANDI curates whole windows, so it sees window-mean scores even when the
            # detector reports per timestep, and the windows themselves for its latent
            # reference sets.
            window = int(self.ctx.cfg.preprocess.window)
            val_scores = np.asarray(self.ctx.scores[executor.model_name]["val"], dtype=np.float64)
            if executor.score_resolution == ScoreResolution.TIMESTEP:
                val_scores = val_scores.reshape(-1, window).mean(axis=1)
            return CANDIStrategy(
                calibration, cfg=self.ctx.cfg.candi, detector=executor,
                val_inputs=executor.val_windows, val_scores=val_scores,
                **{**kwargs, "lr": float(self.ctx.cfg.candi.lr)},
            )
        raise ValueError(f"Unknown TTA method: {self.method}")
