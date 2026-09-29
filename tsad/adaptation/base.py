"""The adaptation strategy interface: decide what is normal, then learn from it.

A strategy answers one question per incoming batch — which observations are normal enough
to learn from — and owns the optimizer that learns from them. Everything it sees is at the
resolution the caller passes: M2N2 gates per timestep, so `scores` is `(B, L)` and the mask
it returns has the same shape (`reference/M2N2/Exp/MLP.py:201-217`).
"""
import abc
import time
from collections import deque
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


class TTAStrategy(abc.ABC):
    """Base class for all TTA gating strategies.

    `calibration_scores` are the held-out validation scores, at the same resolution the
    stream will arrive in. `threshold` is the frozen gate value where the strategy uses
    one; strategies that derive their own gate ignore it.
    """

    def __init__(self, calibration_scores: np.ndarray, threshold: float = None,
                 lr: float = 0.001, history_size: int = 200, **kwargs):
        self.calibration_scores = np.asarray(calibration_scores, dtype=np.float32).ravel()
        self.threshold = threshold
        self.lr = lr
        self.history = deque(self.calibration_scores[-history_size:], maxlen=history_size)
        self._optimizers: Dict[str, object] = {}

    @abc.abstractmethod
    def select(self, scores: np.ndarray) -> Tuple[np.ndarray, Optional[float]]:
        """Return (mask of observations to learn from, the threshold used).

        The mask has the same shape as `scores`, so a window gated per timestep keeps its
        clean timesteps.
        """

    def update(self, executor, x_batch: np.ndarray, scores: np.ndarray,
               external_mask: np.ndarray = None) -> TTAUpdateResult:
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
        if (not getattr(executor, "is_adaptive", False)
                or executor.model_obj is None or n_selected == 0):
            return TTAUpdateResult(
                threshold=threshold, selected_count=n_selected,
                total_count=total, update_mask=mask,
            )

        t0 = time.perf_counter()
        executor.update(x_batch, mask, optimizer=self.optimizer_for(executor))

        # Only observations judged normal enter the history; letting anomalies in inflates
        # whatever the next threshold is derived from.
        self.history.extend(np.asarray(scores)[mask].ravel())
        elapsed = time.perf_counter() - t0

        return TTAUpdateResult(
            elapsed_s=elapsed, threshold=threshold,
            selected_count=n_selected, total_count=total, update_mask=mask,
        )

    def summary(self) -> str | None:
        """One line about what this strategy did, printed at the end of a stream."""
        return None

    def optimizer_for(self, executor):
        """One cached plain-SGD optimizer per detector, stepped once per batch.

        M2N2 adapts with `torch.optim.SGD(params, lr=ttlr)`
        (`reference/M2N2/Exp/MLP.py:184`). Adam was used here before; it carries per-
        parameter state across the stream, which is a different method from the one the
        ablation this arm is meant to reproduce.
        """
        import torch

        name = executor.model_name
        if name not in self._optimizers:
            self._optimizers[name] = torch.optim.SGD(
                executor.model_obj.parameters(), lr=self.lr
            )
        return self._optimizers[name]
