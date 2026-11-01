"""The adaptation strategy interface: decide what is normal, then learn from it.

A strategy answers one question per incoming batch — which observations are normal enough
to learn from — and owns the optimizer that learns from them. Everything it sees is at the
resolution the caller passes: M2N2 gates per timestep, so `scores` is `(B, L)` and the mask
it returns has the same shape (`reference/M2N2/Exp/MLP.py:201-217`).
"""
import abc
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass
class TTAUpdateResult:
    elapsed_s: float = 0.0
    threshold: Optional[float] = None
    selected_count: int = 0
    total_count: int = 0
    update_mask: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))


def clipped_sgd(params, clip_norm=None, **sgd):
    """`torch.optim.SGD` that clips the gradient norm to `clip_norm` before every step (None:
    plain SGD). The CANDI paper clips the test-time update at norm 0.5; `reference/CANDI/config.py:97-98`
    declares it and the released adapters never apply it.

    The caller may set `clip_norm` between steps (`TTAConfig.clip_scale` scales it per update)."""
    import torch

    class ClippedSGD(torch.optim.SGD):
        @torch.no_grad()
        def step(self, closure=None):
            if self.clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    [p for group in self.param_groups for p in group["params"]], self.clip_norm)
            return super().step(closure)

    optimizer = ClippedSGD(params, **sgd)
    optimizer.clip_norm = clip_norm
    return optimizer


class TTAStrategy(abc.ABC):
    """Base class for all TTA gating strategies.

    `calibration_scores` are the held-out validation scores, at the same resolution the
    stream will arrive in. `threshold` is the frozen gate value where the strategy uses
    one; strategies that derive their own gate ignore it.
    """

    def __init__(self, calibration_scores: np.ndarray, threshold: float = None,
                 lr: float = 0.001, momentum: float = 0.0, nesterov: bool = False,
                 weight_decay: float = 0.0, grad_clip: float | None = None, **kwargs):
        self.calibration_scores = np.asarray(calibration_scores, dtype=np.float32).ravel()
        self.threshold = threshold
        self.lr = lr
        self.momentum, self.nesterov, self.weight_decay = momentum, nesterov, weight_decay
        self.grad_clip = grad_clip
        self._optimizers: Dict[str, object] = {}

    @abc.abstractmethod
    def select(self, scores: np.ndarray) -> Tuple[np.ndarray, Optional[float]]:
        """Return (mask of observations to learn from, the threshold used).

        The mask has the same shape as `scores`, so a window gated per timestep keeps its
        clean timesteps.
        """

    def update(self, detector, x_batch: np.ndarray, scores: np.ndarray,
               external_mask: np.ndarray = None, clip_factor: float = 1.0) -> TTAUpdateResult:
        scores = np.asarray(scores, dtype=np.float32)
        total = scores.size
        if total == 0:
            return TTAUpdateResult(total_count=0)

        if external_mask is not None:
            mask = np.asarray(external_mask, dtype=bool)
            threshold = None                      # supplied from outside, e.g. S4-gate
        else:
            mask, threshold = self.select(scores)

        n_selected = int(np.sum(mask))
        if (not getattr(detector, "is_adaptive", False)
                or detector.model_obj is None or n_selected == 0):
            return TTAUpdateResult(
                threshold=threshold, selected_count=n_selected,
                total_count=total, update_mask=mask,
            )

        t0 = time.perf_counter()
        optimizer = self.optimizer_for(detector)
        optimizer.clip_norm = self.grad_clip * clip_factor if self.grad_clip is not None else None
        detector.update(x_batch, mask, optimizer=optimizer)

        elapsed = time.perf_counter() - t0

        return TTAUpdateResult(
            elapsed_s=elapsed, threshold=threshold,
            selected_count=n_selected, total_count=total, update_mask=mask,
        )

    def summary(self) -> str | None:
        """One line about what this strategy did, printed at the end of a stream."""
        return None

    def optimizer_for(self, detector):
        """One cached SGD optimizer per detector, stepped once per batch.

        M2N2 adapts with `torch.optim.SGD(params, lr=ttlr)`
        (`reference/M2N2/Exp/MLP.py:184`): plain, which is what momentum 0, no Nesterov and no
        weight decay give. The CANDI paper's M2N2 baseline sets all three
        (`reference/CANDI/config.py:90-98`) and shares CANDI's gradient clip (`grad_clip`). Adam was used here before; it carries per-
        parameter state across the stream, which is a different method from the one the
        ablation this arm is meant to reproduce.
        """
        name = detector.model_name
        if name not in self._optimizers:
            self._optimizers[name] = clipped_sgd(
                detector.model_obj.parameters(), self.grad_clip, lr=self.lr,
                momentum=self.momentum, nesterov=self.nesterov, weight_decay=self.weight_decay,
            )
        return self._optimizers[name]
