import abc
import functools
from enum import Enum

import numpy as np
from typing import Any, NamedTuple, Optional

from tsad.config import ModelParams, TrainConfig, TTAConfig

SCORE_BATCH = 256   # windows per forward pass when scoring; memory only, never changes a result

class ScoreResolution(str, Enum):
    """The grain a detector's scores come at.

    WINDOW: one per window. TIMESTEP: one per timestep, the resolution M2N2 reports at
    (`A = E.mean(dim=2)`, then `anoscs.reshape(-1)`). WINDOW_NATIVE: one per window,
    evaluated against its own window labels at any stride (CANDI's protocol). Where test
    windows overlap, a TIMESTEP detector's evaluated score is its window's last position
    (`PointAlignment.rows`) and a WINDOW detector's is its window score on the last row.
    """
    WINDOW = "window"
    TIMESTEP = "timestep"
    WINDOW_NATIVE = "window_native"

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


def flatten_windows(x_seq: np.ndarray) -> np.ndarray:
    """(N, window, n_feat) -> (N, window * n_feat), the flattened raw window TSB-AD's
    `feature.py::Window.convert` produces. This project's shared `Preprocessor` already
    windowed and scaled the series upstream, so unlike the reference this skips its own
    internal `Window`/zscore/standardizer pass — re-normalising already-scaled data would
    double-normalise it. Shared by the classical detectors (`isolation_forest.py`, `pca.py`)
    that flatten windows before scoring."""
    return np.asarray(x_seq).reshape(len(x_seq), -1)


class EarlyStopping:
    """Patience-based stopper that keeps the best epoch's weights.

    An epoch improves when its loss is below the best by more than `min_delta`; the run
    stops after `patience` epochs in a row that do not. Matches TSB-AD's
    `EarlyStoppingTorch` (`reference/CANDI/TSB-AD/TSB_AD/utils/torch_utility.py:29-44`),
    except that the best weights are restored (the decided rule).
    """

    def __init__(self, patience: int, min_delta: float):
        self.patience, self.min_delta = patience, min_delta
        self.best_loss, self.best_epoch = float("inf"), None
        self.bad_epochs = 0
        self._state = None

    def step(self, epoch: int, loss: float, model) -> bool:
        """Record one epoch; True when training should stop. A non-finite loss raises: it never
        counts as an improvement, so the run would end with nothing saved and the NaN weights
        kept."""
        if not np.isfinite(loss):
            raise FloatingPointError(
                f"the validation loss is {loss} at epoch {epoch}: the fit diverged")
        if loss < self.best_loss - self.min_delta:
            import copy
            self.best_loss, self.best_epoch, self.bad_epochs = loss, epoch, 0
            self._state = copy.deepcopy(model.state_dict())
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience

    def restore(self, model) -> None:
        """Load the best epoch's weights; nothing to load if no epoch ever improved (NaN)."""
        if self._state is not None:
            model.load_state_dict(self._state)


CANDI_WARMUP_EPOCHS, CANDI_WARMUP_START_LR = 5, 1e-4   # `reference/CANDI/config.py:115-116`


def candi_lr(epoch: float, base_lr: float, max_epoch: int) -> float:
    """CANDI's learning rate at a fractional epoch (`reference/CANDI/utils/lr_policy.py`):
    cosine from `base_lr` at the end of the warm-up to 0 at `max_epoch`, replaced during the
    first `CANDI_WARMUP_EPOCHS` by a line from `CANDI_WARMUP_START_LR` to `base_lr`."""
    import math
    offset = CANDI_WARMUP_EPOCHS

    def cosine(e):
        return base_lr * (math.cos(math.pi * (e - offset) / (max_epoch - offset)) + 1.0) * 0.5

    if epoch < CANDI_WARMUP_EPOCHS:
        slope = (cosine(CANDI_WARMUP_EPOCHS) - CANDI_WARMUP_START_LR) / CANDI_WARMUP_EPOCHS
        return epoch * slope + CANDI_WARMUP_START_LR
    return cosine(epoch)


def make_optimizer(params, train: TrainConfig, optimizer_cls=None):
    """The fit loop's optimizer: `optimizer_cls` when a detector insists on one, otherwise
    what `train.optimizer` names, at `train.lr` and `train.weight_decay`."""
    import torch.optim as optim
    cls = optimizer_cls or (optim.Adam if train.optimizer == "adam" else optim.AdamW)
    return cls(params, lr=train.lr, weight_decay=train.weight_decay)


class Detector(abc.ABC):
    """
    Base class for all detectors.
    Defines the standard interface for training and scoring.
    Adaptive behaviors (TTA) are managed by the TTAManager.

    `score_direction` states which end of the score scale means "anomalous". A detector
    knows this; it is not something to infer from a score distribution at runtime.
    """

    score_direction: str = "higher_is_worse"
    score_resolution: ScoreResolution = ScoreResolution.WINDOW
    # Set once per run by `set_score_protocol` (`ExperimentConfig.score_protocol`); a detector never chooses it.
    score_protocol: str = "per_position"

    def __init_subclass__(cls, **kwargs):
        """Make `score` honour `score_protocol` for every detector, so none implements the protocol itself: under
        "window_mean" a detector that scores per window position reports the mean over the window."""
        super().__init_subclass__(**kwargs)
        own = cls.__dict__.get("score")
        if own is None:
            return

        @functools.wraps(own)
        def score(self, x_seq, *args, **kw):
            result = own(self, x_seq, *args, **kw)
            if self.score_protocol == "window_mean" and np.ndim(result.scores) == 2:
                result = result._replace(scores=np.asarray(result.scores).mean(axis=1))
            return result

        cls.score = score

    def set_score_protocol(self, protocol: str) -> None:
        """Report at `protocol`'s grain. "window_mean" scores are one per window (the mean of its position scores) and are evaluated against window
        labels at any stride, whatever grain the detector computes at; "per_position" leaves the detector at its own
        grain, evaluated on the last row of each window."""
        if protocol not in ("per_position", "window_mean"):
            raise ValueError(f"Unknown score protocol {protocol!r}; expected 'per_position' or 'window_mean'.")
        self.score_protocol = protocol
        if protocol == "window_mean":
            self.score_resolution = ScoreResolution.WINDOW_NATIVE
        else:
            self.__dict__.pop("score_resolution", None)      # back to the class's own grain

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

    def observe(self, x_seq, mask=None) -> None:
        """Fold one incoming batch into the trend estimate, before it is scored.

        M2N2 does this once per batch at the top of its online loop
        (`reference/M2N2/Exp/MLP.py:196`), and never during training. `mask` (one flag per window position)
        folds only the positions the gate passed (`tta.detrend_gated`); None folds the whole batch.
        """
        if self.detrender is None:
            return
        import torch
        from tsad.config import DEVICE
        keep = None if mask is None else torch.as_tensor(np.asarray(mask, dtype=bool)).to(DEVICE)
        self.detrender.observe(torch.as_tensor(np.asarray(x_seq, dtype=np.float32)).to(DEVICE), keep)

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
        """Undo every test-time update: weights back to the fit, trend back to zero, any
        side-networks (CANDI's SANA) detached and the backbone trainable again.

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
        if self.sana_in is not None:
            self.sana_in = self.sana_out = None
            if self.model_obj is not None:
                for param in self.model_obj.parameters():
                    param.requires_grad = True

    def adapted_state(self) -> dict:
        """Everything test-time adaptation changes (weights, trend, side-networks), copied: a checkpoint the S4-gate
        can roll back to (`load_adapted_state`) when an update made the scores worse."""
        import copy
        parts = {"model": self.model_obj, "detrender": self.detrender, "sana_in": self.sana_in, "sana_out": self.sana_out}
        return {k: copy.deepcopy(m.state_dict()) for k, m in parts.items() if m is not None}

    def load_adapted_state(self, state: dict) -> None:
        parts = {"model": self.model_obj, "detrender": self.detrender, "sana_in": self.sana_in, "sana_out": self.sana_out}
        for k, m in parts.items():
            if m is not None and k in state:
                m.load_state_dict(state[k])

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
    def fit(self, x_train: np.ndarray, x_val: Optional[np.ndarray] = None):
        """Train the model on the full training set. `x_val` is the calibration tail a
        detector with epochs monitors for early stopping; without it, or with
        `train.patience` None, every epoch runs."""
        pass

    @abc.abstractmethod
    def score(self, x: np.ndarray) -> ScoreResult:
        """Produce anomaly scores and optional per-dimension scores."""
        pass

    def update(self, x_batch: np.ndarray, mask: np.ndarray, optimizer: Any = None) -> None:
        """Apply a TTA update to selected samples. Static models may no-op."""
        return None

    # ------------------------------------------------------------------
    # Classical-detector plumbing (isolation_forest.py, pca.py repeated this)
    # ------------------------------------------------------------------
    def _detrend(self, x_seq: np.ndarray) -> np.ndarray:
        """No-op unless `cfg.tta.detrend` attached a `Detrender` (`build_detrender`).
        Fit-time calls are always a no-op regardless — the mean is zero until `observe()`
        runs it during streaming (`experiments/cells/streaming.py`), same as every other
        detrended model."""
        if self.detrender is None:
            return x_seq
        import torch
        from tsad.config import DEVICE
        x = torch.as_tensor(np.asarray(x_seq, dtype=np.float32)).to(DEVICE)
        return self.detrend(x).cpu().numpy()

    # ------------------------------------------------------------------
    # Shared training/scoring plumbing (MLP, LSTM-AE, GRU-AE, USAD repeated these at
    # about nine sites between them before this existed)
    # ------------------------------------------------------------------
    def reconstruct_through(self, model_fn, x):
        """`side_out(retrend(model_fn(detrend(side_in(x)))))` — the detrend/SANA wiring
        every reconstruction detector wraps its own forward call in (`model_fn` is that
        call: `self.model_obj` directly, or a lambda that flattens/reshapes around it)."""
        return self.side_out(self.retrend(model_fn(self.detrend(self.side_in(x)))))

    def _start_early_stopping(self, x_val, log_tag: str) -> Optional[EarlyStopping]:
        """The stopper for this fit, or None (and one line saying so) when `x_val` is
        missing or `train.patience` is None."""
        if x_val is not None and self.train.best_every is not None:
            return EarlyStopping(patience=self.train.epochs + 1, min_delta=0.0)   # never stops
        if x_val is None or self.train.patience is None:
            print(f"    [{log_tag}] Early stopping off: {self.train.epochs} epochs, last epoch kept")
            return None
        return EarlyStopping(self.train.patience, self.train.min_delta)

    def _finish_early_stopping(self, stopper: EarlyStopping, log_tag: str, epoch: int) -> None:
        """Put the best epoch's weights back and log how the run ended."""
        stopper.restore(self.model_obj)
        epochs = self.train.epochs
        ended = (f"Early stopped at epoch {epoch}/{epochs}" if epoch < epochs
                 else f"Ran all {epochs} epochs")
        print(f"    [{log_tag}] {ended} | best epoch {stopper.best_epoch} "
              f"(val {stopper.best_loss:.6f}), weights restored")

    def _validation_mse(self, x_val: np.ndarray, reconstruct) -> float:
        """Mean squared reconstruction error over the whole tail: the training loss's
        quantity, measured on held-out windows. `reconstruct` maps a batch to its
        reconstruction."""
        import torch

        self.model_obj.eval()
        with torch.no_grad():
            per_window = self.batched(
                x_val, lambda b: ((reconstruct(b) - b) ** 2).flatten(1).mean(1).cpu().numpy())
        return float(per_window.mean())

    def fit_reconstruction(self, x_train_seq: np.ndarray, log_tag: str, optimizer_cls=None,
                           x_val: Optional[np.ndarray] = None) -> None:
        """The epoch loop MLP, LSTM-AE and GRU-AE each repeated: build the detrender, one
        optimizer over `self.model_obj` at `self.train`'s lr/weight_decay, shuffled
        batches of `self.train.batch_size`, plain MSE between `self._reconstruct(b)` and
        `b`, printed every ~1/5 epochs. With `x_val` and `train.patience` it stops early on
        the tail's reconstruction MSE and keeps the best epoch; with `train.best_every` it
        checks the tail at that cadence, never stops early, and keeps the best checkpoint.
        `train.lr_schedule` and `train.optimizer` select CANDI's recipe. USAD's two-decoder
        adversarial loop does not fit this shape and keeps its own.
        """
        import torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, TensorDataset
        from tsad.config import DEVICE

        N, W, D = x_train_seq.shape
        self._window, self._n_feat = W, D
        self.build_detrender(D)

        epochs, batch_size = self.train.epochs, self.train.batch_size
        optimizer = make_optimizer(self.model_obj.parameters(), self.train, optimizer_cls)

        x = torch.from_numpy(x_train_seq.astype(np.float32))
        loader = DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=True)
        stopper = self._start_early_stopping(x_val, log_tag)

        for epoch in range(1, epochs + 1):
            self.model_obj.train()
            total = 0.0
            for step, (b,) in enumerate(loader, start=1):
                if self.train.lr_schedule == "candi":
                    lr = candi_lr(epoch - 1 + step / len(loader), self.train.lr, epochs)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                b = b.to(DEVICE)
                optimizer.zero_grad()
                loss = F.mse_loss(self._reconstruct(b), b)
                loss.backward()
                optimizer.step()
                total += loss.item()
            val_log, stop = "", False
            checked = self.train.best_every is None or epoch % self.train.best_every == 0 or epoch == epochs
            if stopper is not None and checked:
                val = self._validation_mse(x_val, self._reconstruct)
                stop = stopper.step(epoch, val, self.model_obj)
                val_log = f" | Val: {val:.6f}"
            if epoch == 1 or epoch % max(1, epochs // 5) == 0:
                print(f"    [{log_tag}] Epoch {epoch}/{epochs} | Loss: {total / len(loader):.6f}{val_log}")
            if stop:
                break

        if stopper is not None:
            self._finish_early_stopping(stopper, log_tag, epoch)
        self.model_obj.eval()

    def batched(self, x_seq: np.ndarray, fn, batch_size: int = SCORE_BATCH):
        """Run `fn` over `x_seq` (N, ...) `batch_size` rows at a time on DEVICE,
        concatenating the results. `fn` returns one array, or a tuple of arrays scored
        together (e.g. a score and its per-dimension breakdown), concatenated position by
        position so the two stay aligned.
        """
        import torch
        from tsad.config import DEVICE

        x = torch.from_numpy(np.asarray(x_seq, dtype=np.float32))
        parts = [fn(x[i:i + batch_size].to(DEVICE)) for i in range(0, len(x), batch_size)]
        if isinstance(parts[0], tuple):
            return tuple(np.concatenate(col) for col in zip(*parts))
        return np.concatenate(parts)

    def masked_tta_update(self, x_batch: np.ndarray, mask: np.ndarray, optimizer: Any,
                           point_errors, disable_cudnn: bool = False) -> None:
        """The M2N2 TTA step every adaptive detector repeated: `(point_errors(x) *
        mask).mean()` over the whole batch, not only the selected points
        (`reference/M2N2/Exp/MLP.py:215` — dividing by the selection instead would make
        the step size depend on how much of the batch was usable). Stays in eval mode
        throughout (this project's choice: keeps dropout from perturbing the step).
        `point_errors(x)` is each detector's own per-timestep error, already wrapped in
        its own detrend/SANA wiring.

        `disable_cudnn=True` (the recurrent detectors) works around cudnn's "RNN backward
        can only be called in training mode" restriction on a CUDA LSTM/GRU held in eval
        mode: it forces the generic autograd path for this call only, which has no such
        restriction and changes nothing about the computed gradient.
        """
        mask_np = np.asarray(mask, dtype=bool)
        if not mask_np.any():
            return
        if optimizer is None:
            raise ValueError(
                "update() requires an optimizer; the TTA strategy owns it "
                "(see tsad/adaptation/base.py)."
            )
        import torch
        from tsad.config import DEVICE

        self.model_obj.eval()
        x = torch.from_numpy(np.asarray(x_batch, dtype=np.float32)).to(DEVICE)
        mask_t = torch.from_numpy(mask_np).to(DEVICE)

        def step():
            A = point_errors(x)
            mask_2d = (mask_t.unsqueeze(1).expand_as(A) if mask_t.ndim == 1
                       else mask_t.reshape_as(A)).float()
            optimizer.zero_grad()
            loss = (A * mask_2d).mean()
            loss.backward()
            optimizer.step()

        if disable_cudnn:
            with torch.backends.cudnn.flags(enabled=False):
                step()
        else:
            step()

