"""MLP reconstruction detector — M2N2's own backbone.

Port of `reference/M2N2/models/MLP.py`. The window is flattened, pushed through three
linear layers down to the latent size and three back up, and the reconstruction error is
the anomaly score:

    Encoder: Linear(W*C -> W*C/2) ReLU  Linear(-> W*C/4) ReLU  Linear(-> latent) ReLU
    Decoder: Linear(latent -> W*C/4) ReLU  Linear(-> W*C/2) ReLU  Linear(-> W*C)

The decoder's last layer has no activation, which is what makes this the model to test
detrending on: nothing bounds the output, so shifting the input by a trend estimate does
not fight the architecture the way USAD's Sigmoid does. M2N2 attaches its `Detrender` to
this model and to THOC, and to no others.

Training is AdamW at `cfg.train.lr` with `cfg.train.weight_decay` (M2N2's `L2_reg`, 0 by
default — optimizer construction at `reference/M2N2/Exp/MLP.py:39`) on plain MSE
(`Exp/MLP.py:79-90`). The anomaly score is `A = E.mean(dim=2)`, one value per timestep.
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from tsad.config import DEVICE, MLPParams, TrainConfig, TTAConfig
from tsad.detectors.base import SCORE_BATCH, BaseExecutor, ScoreResult


class _Encoder(nn.Module):
    def __init__(self, input_size: int, latent_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, input_size // 2), nn.ReLU(),
            nn.Linear(input_size // 2, input_size // 4), nn.ReLU(),
            nn.Linear(input_size // 4, latent_size), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class _Decoder(nn.Module):
    def __init__(self, input_size: int, latent_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_size, input_size // 4), nn.ReLU(),
            nn.Linear(input_size // 4, input_size // 2), nn.ReLU(),
            nn.Linear(input_size // 2, input_size),
        )

    def forward(self, z):
        return self.net(z)


class MLPModel(nn.Module):
    def __init__(self, input_size: int, latent_size: int):
        super().__init__()
        self.encoder = _Encoder(input_size, latent_size)
        self.decoder = _Decoder(input_size, latent_size)

    def forward(self, x_flat):
        return self.decoder(self.encoder(x_flat))


class MLPExecutor(BaseExecutor):
    """`score_protocol` picks whose evaluation convention this instance reports at:

    - `"m2n2"` (default): `A = E.mean(dim=2)`, one score per timestep
      (`reference/M2N2/Exp/MLP.py`) — the thesis grid's protocol, requiring
      `stride_test == window` so the per-timestep expansion tiles the series exactly.
    - `"candi"`: `score.mean(dim=(1, 2))`, one score per window
      (`reference/CANDI/models/mlp/modeling_mlp.py:52`, `get_anomaly_scores`) — CANDI's own
      protocol, valid at any stride because it is never expanded past the window it was
      scored on.
    """

    score_resolution = "timestep"

    def __init__(self, model_name: str, n_feat: int, window: int, params: MLPParams,
                 train: TrainConfig, tta: TTAConfig):
        super().__init__(model_name, params, train, tta)
        self._window = window
        self._n_feat = n_feat
        self.model_obj = MLPModel(
            input_size=window * n_feat,
            latent_size=params.latent_dim,
        ).to(DEVICE)
        self.is_adaptive = True
        self._score_protocol = params.score_protocol
        if self._score_protocol == "candi":
            self.score_resolution = "window_native"

    # ------------------------------------------------------------------
    # Reconstruction
    # ------------------------------------------------------------------
    def _reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Detrend in, reconstruct, trend back — the order `models/MLP.py:26-38` uses.

        When CANDI's side-networks are attached they wrap that: the input is shaped by
        `sana_in` before the model sees it and the output corrected by `sana_out`
        afterwards (`reference/CANDI/tta/candi/adapter_candi.py:299-306`).
        """
        x = self.side_in(x)
        out = self.retrend(self.model_obj(self.detrend(x).reshape(x.shape[0], -1)).reshape(x.shape))
        return self.side_out(out)

    @torch.no_grad()
    def representations(self, x_seq) -> np.ndarray:
        """L2-normalised encoder output (`reference/CANDI/models/mlp/modeling_mlp.py:60-72`)."""
        self.model_obj.eval()
        x = torch.as_tensor(np.asarray(x_seq, dtype=np.float32)).to(DEVICE)
        x = self.side_in(x)
        z = self.model_obj.encoder(self.detrend(x).reshape(x.shape[0], -1))
        return F.normalize(z, p=2, dim=1).cpu().numpy()

    def _point_errors(self, x: torch.Tensor) -> torch.Tensor:
        """`A = E.mean(dim=2)`, shape (B, W)."""
        return ((x - self._reconstruct(x)) ** 2).mean(dim=2)

    def _window_errors(self, x: torch.Tensor) -> torch.Tensor:
        """CANDI's own score: mean over time too, shape (B,) — one value per window."""
        return self._point_errors(x).mean(dim=1)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(self, x_train_seq: np.ndarray):
        t0 = time.perf_counter()
        N, W, D = x_train_seq.shape
        self._window, self._n_feat = W, D
        self.build_detrender(D)

        epochs = self.train.epochs
        batch_size = self.train.batch_size
        optimizer = optim.AdamW(
            self.model_obj.parameters(),
            lr=self.train.lr,
            weight_decay=self.train.weight_decay,
        )

        x = torch.from_numpy(x_train_seq.astype(np.float32))
        loader = DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=True)

        for epoch in range(1, epochs + 1):
            self.model_obj.train()
            total = 0.0
            for (b,) in loader:
                b = b.to(DEVICE)
                optimizer.zero_grad()
                loss = F.mse_loss(self._reconstruct(b), b)
                loss.backward()
                optimizer.step()
                total += loss.item()
            if epoch == 1 or epoch % max(1, epochs // 5) == 0:
                print(f"    [MLP] Epoch {epoch}/{epochs} | Loss: {total/len(loader):.6f}")

        self.model_obj.eval()
        self.train_s = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    @torch.no_grad()
    def score(self, x_seq: np.ndarray) -> ScoreResult:
        self.model_obj.eval()
        x = torch.from_numpy(x_seq.astype(np.float32))
        scores, dims = [], []
        for i in range(0, len(x), SCORE_BATCH):
            b = x[i:i + SCORE_BATCH].to(DEVICE)
            errors = (b - self._reconstruct(b)) ** 2
            if self._score_protocol == "candi":
                scores.append(errors.mean(dim=(1, 2)).cpu().numpy())   # (B,)
            else:
                scores.append(errors.mean(dim=2).cpu().numpy())        # (B, W)
            dims.append(errors.mean(dim=1).cpu().numpy())              # (B, D)
        return ScoreResult(np.concatenate(scores), np.concatenate(dims))

    @torch.no_grad()
    def point_scores(self, x_seq: np.ndarray) -> np.ndarray:
        self.model_obj.eval()
        x = torch.from_numpy(x_seq.astype(np.float32))
        errors = self._window_errors if self._score_protocol == "candi" else self._point_errors
        return np.concatenate([
            errors(x[i:i + SCORE_BATCH].to(DEVICE)).cpu().numpy()
            for i in range(0, len(x), SCORE_BATCH)
        ])

    # ------------------------------------------------------------------
    # TTA update — `reference/M2N2/Exp/MLP.py:212-217`
    # ------------------------------------------------------------------
    def update(self, x_batch: np.ndarray, mask: np.ndarray, optimizer=None) -> None:
        mask_np = np.asarray(mask, dtype=bool)
        if not mask_np.any():
            return
        if optimizer is None:
            raise ValueError(
                "update() requires an optimizer; the TTA strategy owns it "
                "(see tsad/adaptation/base.py)."
            )

        # Stays in eval mode: the reference never switches to train() inside its online
        # loop. This model has no dropout either way.
        self.model_obj.eval()
        x = torch.from_numpy(x_batch.astype(np.float32)).to(DEVICE)
        A = self._point_errors(x)

        mask_t = torch.from_numpy(mask_np).to(DEVICE)
        mask_2d = (mask_t.unsqueeze(1).expand_as(A) if mask_t.ndim == 1
                   else mask_t.reshape_as(A)).float()

        optimizer.zero_grad()
        loss = (A * mask_2d).mean()
        loss.backward()
        optimizer.step()
