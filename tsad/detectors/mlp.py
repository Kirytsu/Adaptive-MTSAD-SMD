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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tsad.config import DEVICE, MLPParams, TrainConfig, TTAConfig
from tsad.detectors.base import Detector, ScoreResolution, ScoreResult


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


class MLPDetector(Detector):
    """`score_protocol` picks whose evaluation convention this instance reports at:

    - `"m2n2"` (default): `A = E.mean(dim=2)`, one score per position of each window
      (`reference/M2N2/Exp/MLP.py`) — the thesis grid's protocol; the alignment keeps the
      last position of each window when the windows overlap.
    - `"candi"`: `score.mean(dim=(1, 2))`, one score per window
      (`reference/CANDI/models/mlp/modeling_mlp.py:52`, `get_anomaly_scores`) — CANDI's own
      protocol, valid at any stride because it is never expanded past the window it was
      scored on.
    """

    score_resolution = ScoreResolution.TIMESTEP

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
            self.score_resolution = ScoreResolution.WINDOW_NATIVE

    # ------------------------------------------------------------------
    # Reconstruction
    # ------------------------------------------------------------------
    def _reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Detrend in, reconstruct, trend back — the order `models/MLP.py:26-38` uses.

        When CANDI's side-networks are attached they wrap that: the input is shaped by
        `sana_in` before the model sees it and the output corrected by `sana_out`
        afterwards (`reference/CANDI/tta/candi/adapter_candi.py:299-306`).
        """
        flat_model = lambda z: self.model_obj(z.reshape(z.shape[0], -1)).reshape(z.shape)
        return self.reconstruct_through(flat_model, x)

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
    def fit(self, x_train_seq: np.ndarray, x_val: np.ndarray = None):
        self.fit_reconstruction(x_train_seq, "MLP", x_val=x_val)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    @torch.no_grad()
    def score(self, x_seq: np.ndarray) -> ScoreResult:
        self.model_obj.eval()

        def step(b):
            errors = (b - self._reconstruct(b)) ** 2
            score = (errors.mean(dim=(1, 2)) if self._score_protocol == "candi"
                      else errors.mean(dim=2))                         # (B,) or (B, W)
            return score.cpu().numpy(), errors.mean(dim=1).cpu().numpy()  # dims: (B, D)

        scores, dims = self.batched(x_seq, step)
        return ScoreResult(scores, dims)

    @torch.no_grad()
    def point_scores(self, x_seq: np.ndarray) -> np.ndarray:
        self.model_obj.eval()
        errors = self._window_errors if self._score_protocol == "candi" else self._point_errors
        return self.batched(x_seq, lambda b: errors(b).cpu().numpy())

    # ------------------------------------------------------------------
    # TTA update — `reference/M2N2/Exp/MLP.py:212-217`
    # ------------------------------------------------------------------
    def update(self, x_batch: np.ndarray, mask: np.ndarray, optimizer=None) -> None:
        self.masked_tta_update(x_batch, mask, optimizer, self._point_errors)
