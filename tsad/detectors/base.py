import abc
from enum import Enum

import numpy as np
from typing import Any, NamedTuple, Optional

from tsad.config import ModelParams, TrainConfig, TTAConfig

SCORE_BATCH = 256   # windows per forward pass when scoring; memory only, never changes a result

class ScoreResolution(str, Enum):
    """The grain a detector's scores come at.

    WINDOW: one per window. TIMESTEP: one per timestep, the resolution M2N2 reports at
    (`A = E.mean(dim=2)`, then `anoscs.reshape(-1)`). WINDOW_NATIVE: one per window,
    evaluated against its own window labels at any stride (CANDI's protocol). RAW_NATIVE:
    one per raw timestep of the unwindowed series (Alves's floors).
    """
    WINDOW = "window"
    TIMESTEP = "timestep"
    WINDOW_NATIVE = "window_native"
    RAW_NATIVE = "raw_native"

    @property
    def is_native(self) -> bool:
        """Already at its final evaluation grain: never expanded to timesteps, and scored
        against its own label array rather than the tiled point labels."""
        return self != ScoreResolution.WINDOW


class ScoreResult(NamedTuple):
    """What a detector reports for a batch of windows.

    Unpacks as `scores, dim_scores`, so callers written against the old two-tuple keep
    working while reading `.scores` stays explicit.
    """
    scores: np.ndarray
    dim_scores: Optional[np.ndarray]


class BaseExecutor(abc.ABC):
    """
    Base class for all model executors.
    Defines the standard interface for training and scoring.
    Adaptive behaviors (TTA) are managed by the TTAManager.

    `score_direction` states which end of the score scale means "anomalous". A detector
    knows this; it is not something to infer from a score distribution at runtime.
    """

    score_direction: str = "higher_is_worse"
    score_resolution: ScoreResolution = ScoreResolution.WINDOW
    def __init__(self, model_name: str, params: ModelParams, train: TrainConfig, tta: TTAConfig):
        self.model_name = model_name
        self.params = params
        self.train = train
        self.tta = tta
        self.registry_key = None
        self.model_obj = None
        self.is_adaptive = False # Default: static model
        # Set when the config asks for detrending; only deep detectors build one.
        self.detrender = None
        # Set when an adaptation method attaches side-networks (CANDI's SANA).
        self.sana_in = None
        self.sana_out = None

    # ------------------------------------------------------------------
    # Detrending (M2N2's test-time normalization; see tsad/adaptation/detrend.py)
    # ------------------------------------------------------------------
    def build_detrender(self, n_feat: int) -> None:
        """Attach a trend estimate if the config asks for one. Safe to call repeatedly."""
        if not self.tta.detrend or self.detrender is not None:
            return
        from tsad.adaptation.detrend import Detrender
        from tsad.config import DEVICE
        self.detrender = Detrender(n_feat, gamma=self.tta.gamma).to(DEVICE)

    def observe(self, x_seq) -> None:
        """Fold one incoming batch into the trend estimate, before it is scored.

        M2N2 does this once per batch at the top of its online loop
        (`reference/M2N2/Exp/MLP.py:196`), and never during training.
        """
        if self.detrender is None:
            return
        import torch
        from tsad.config import DEVICE
        self.detrender.observe(torch.as_tensor(np.asarray(x_seq, dtype=np.float32)).to(DEVICE))

    def detrend(self, x):
        """Subtract the current trend before reconstruction."""
        return x if self.detrender is None else self.detrender.normalize(x)

    def retrend(self, x):
        """Add it back, so the error is measured on the original scale."""
        return x if self.detrender is None else self.detrender.denormalize(x)

    def side_in(self, x):
        """`x + sana_in(x)` once CANDI's side-networks are attached, `x` before
        (`reference/CANDI/models/mlp/modeling_mlp.py:43`, and `:64-65` for the
        representation FPM curates on)."""
        return x if self.sana_in is None else x + self.sana_in(x)

    def side_out(self, out):
        """`out - sana_out(out)` once attached (`modeling_mlp.py:45`), `out` before."""
        return out if self.sana_out is None else out - self.sana_out(out)

    def snapshot(self) -> None:
        """Remember the fitted weights, so a later scenario can start from them again.

        Only a detector that adapts has anything to remember; a classical one is the same
        model in every cell.
        """
        if not self.is_adaptive or self.model_obj is None:
            return
        import copy
        self._fitted_state = copy.deepcopy(self.model_obj.state_dict())

    def restore(self) -> None:
        """Undo every test-time update: weights back to the fit, trend back to zero.

        M2N2 begins each online run with `self.load_trained_model()`
        (`reference/M2N2/Exp/MLP.py:174`). Without this, a second streaming scenario in
        the same process inherits the first one's adaptation and is not the cell it says
        it is.
        """
        state = getattr(self, "_fitted_state", None)
        if state is not None and self.model_obj is not None:
            self.model_obj.load_state_dict(state)
        if self.detrender is not None:
            import torch
            with torch.no_grad():
                self.detrender.mean.zero_()

    # ------------------------------------------------------------------
    # Hooks an adaptation method may need (see tsad/adaptation/)
    # ------------------------------------------------------------------
    def representations(self, x_seq) -> np.ndarray:
        """The detector's latent view of each window, L2-normalised, shape (B, D).

        CANDI curates in this space; a detector that has no latent space says so.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no latent representation to curate in."
        )

    def attach_side_networks(self, factory, gating_init: float = 0.0) -> None:
        """Freeze this detector and put two trainable side-networks around it.

        `reference/CANDI/tta/candi/adapter_candi.py:108-118`: the backbone's parameters
        stop requiring gradients and only the side-networks learn.
        """
        from tsad.config import DEVICE

        for param in self.model_obj.parameters():
            param.requires_grad = False
        self.sana_in = factory(self._n_feat, self._window, gating_init).to(DEVICE)
        self.sana_out = factory(self._n_feat, self._window, gating_init).to(DEVICE)

    def trainable_parameters(self):
        """Whatever an adaptation step is allowed to move."""
        if self.sana_in is not None:
            return list(self.sana_in.parameters()) + list(self.sana_out.parameters())
        return list(self.model_obj.parameters())

    def adaptation_loss(self, x_batch):
        """Plain MSE between a batch and its reconstruction, for a buffered update."""
        import torch
        from tsad.config import DEVICE

        x = torch.as_tensor(np.asarray(x_batch, dtype=np.float32)).to(DEVICE)
        return ((self._reconstruct(x) - x) ** 2).mean()

    def calibrate(self, x_val) -> None:
        """Learn whatever must come from held-out data. Most detectors need nothing."""
        return None

    def point_scores(self, x_seq) -> np.ndarray:
        """One anomaly score per timestep, shape (B, W).

        Gating per timestep needs this; a detector that cannot produce it (a classical one
        scoring whole windows) says so rather than returning a window score in disguise.
        """
        raise NotImplementedError(
            f"{type(self).__name__} scores whole windows; it has no per-timestep score."
        )

    @abc.abstractmethod
    def fit(self, x_train: np.ndarray):
        """Train the model on the full training set."""
        pass

    @abc.abstractmethod
    def score(self, x: np.ndarray) -> ScoreResult:
        """Produce anomaly scores and optional per-dimension scores."""
        pass

    def update(self, x_batch: np.ndarray, mask: np.ndarray, optimizer: Any = None) -> None:
        """Apply a TTA update to selected samples. Static models may no-op."""
        return None

