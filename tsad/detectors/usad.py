"""
USAD: UnSupervised Anomaly Detection on Multivariate Time Series.

Architecture (M2N2 aligned — USAD.py):
  Encoder: Linear(W*C → W*C/2 → W*C/4 → latent_dim), ReLU activations
  Decoder1: Linear(latent_dim → W*C/4 → W*C/2 → W*C), Sigmoid output
  Decoder2: Linear(latent_dim → W*C/4 → W*C/2 → W*C), Sigmoid output

  Note: Input is flattened: (B, W, C) → (B, W*C)
  Note: Sigmoid output is correct when input data is in [0,1] (raw) or
        after MinMax scaling. For StandardScaler, Sigmoid acts as a soft
        bounding constraint which can still work but may clip large values.

Scoring Formula (M2N2 aligned):
  E = α * (x - W1(E(x)))² + β * (x - W2(E(W1(E(x)))))²
  α=0.1, β=0.9  ← M2N2 default for test-time evaluation

Training (adversarial, epoch-indexed):
  Phase 1 (AE1): min_AE1  (1/n)*‖x-W1‖² + (1-1/n)*‖x-W2(E(W1(x)))‖²
  Phase 2 (AE2): min_AE2  (1/n)*‖x-W2‖² - (1-1/n)*‖x-W2(E(W1(x)))‖²

  where n = current epoch (1-indexed).

Reference:
  Audibert et al., "USAD: UnSupervised Anomaly Detection on Multivariate
  Time Series", KDD 2020.
  reference/M2N2/Exp/USAD.py  (recon_error_criterion, _process_batch). M2N2 ships
  no online loop for USAD; the update below applies its MLP loop to this model.
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from tsad.config import DEVICE
from tsad.detectors.base import BaseExecutor, ScoreResult


# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------
class _Encoder(nn.Module):
    def __init__(self, input_size: int, latent_size: int):
        super().__init__()
        h1 = max(input_size // 2, latent_size)
        h2 = max(input_size // 4, latent_size)
        self.net = nn.Sequential(
            nn.Linear(input_size, h1), nn.ReLU(),
            nn.Linear(h1, h2),         nn.ReLU(),
            nn.Linear(h2, latent_size), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class _Decoder(nn.Module):
    """Sigmoid output (M2N2 reference)."""
    def __init__(self, input_size: int, latent_size: int):
        super().__init__()
        h1 = max(input_size // 4, latent_size)
        h2 = max(input_size // 2, latent_size)
        self.net = nn.Sequential(
            nn.Linear(latent_size, h1), nn.ReLU(),
            nn.Linear(h1, h2),          nn.ReLU(),
            nn.Linear(h2, input_size),  nn.Sigmoid(),
        )

    def forward(self, z):
        return self.net(z)


class USADModel(nn.Module):
    def __init__(self, input_size: int, latent_size: int):
        super().__init__()
        self.encoder  = _Encoder(input_size, latent_size)
        self.decoder1 = _Decoder(input_size, latent_size)
        self.decoder2 = _Decoder(input_size, latent_size)

    def forward(self, x_flat):
        z  = self.encoder(x_flat)
        w1 = self.decoder1(z)
        w2 = self.decoder2(z)
        return w1, w2


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------
class USADExecutor(BaseExecutor):
    score_resolution = "timestep"

    def __init__(self, model_name: str, input_size: int, config: dict):
        super().__init__(model_name, config)
        latent_size = config.get("latent_size", 40)
        self.alpha = config.get("alpha", 0.1)
        self.beta  = config.get("beta",  0.9)

        self.model_obj = USADModel(input_size=input_size, latent_size=latent_size)
        self.model_obj.to(DEVICE)
        self.is_adaptive = True

        # Infer W and D from input_size when scoring
        # These are set during fit()
        self._window = config.get("WINDOW", config.get("window", 100))
        self._n_feat = input_size // self._window  # D

    # ------------------------------------------------------------------
    # Scoring helpers
    # ------------------------------------------------------------------
    def _error_flat(self, x_flat: torch.Tensor) -> torch.Tensor:
        """
        Compute element-wise USAD score (B, W*D).
        E = α*(x-W1)² + β*(x-W2')²
        where W2' = W2(E(W1(E(x))))

        With a detrender attached the trend is subtracted before the encoder and added
        back to both reconstructions, so the error is measured on the original scale —
        the order M2N2's MLP uses (`reference/M2N2/models/MLP.py:30-37`). Caveat: USAD's
        decoders end in a Sigmoid, so shifting its inputs away from [0, 1] degrades the
        reconstruction; the faithful home for detrending is the MLP detector.

        With CANDI's side-networks attached, `sana_in` shapes the input once and
        `sana_out` corrects both reconstructions the score is built from. CANDI never ran
        USAD; correcting both, rather than only W1, is this project's reading of "the
        output of the frozen detector".
        """
        shape = (-1, self._window, self._n_feat)
        x_in = self.side_in(x_flat.reshape(shape))

        def decode(decoder, z):
            return self.side_out(self.retrend(decoder(z).reshape(shape))).reshape(x_flat.shape)

        w1 = decode(self.model_obj.decoder1, self.model_obj.encoder(
            self.detrend(x_in).reshape(x_flat.shape)))
        w2p = decode(self.model_obj.decoder2, self.model_obj.encoder(
            self.detrend(w1.reshape(shape)).reshape(x_flat.shape)))
        return self.alpha * (x_flat - w1) ** 2 + self.beta * (x_flat - w2p) ** 2

    @torch.no_grad()
    def representations(self, x_seq) -> np.ndarray:
        """The shared encoder's output, L2-normalised, as CANDI defines FPM's space for
        its MLP (`reference/CANDI/models/mlp/modeling_mlp.py:60-72`)."""
        self.model_obj.eval()
        x = torch.as_tensor(np.asarray(x_seq, dtype=np.float32)).to(DEVICE)
        x_in = self.detrend(self.side_in(x)).reshape(x.shape[0], -1)
        return F.normalize(self.model_obj.encoder(x_in), p=2, dim=1).cpu().numpy()

    def adaptation_loss(self, x_batch):
        """CANDI's loss is the MSE between a window and its corrected reconstruction
        (`adapter_candi.py:299-309`); USAD's reconstruction is its two-decoder score, so the
        loss is that score's mean."""
        x = np.asarray(x_batch, dtype=np.float32)
        return self._error_flat(torch.from_numpy(x.reshape(len(x), -1)).to(DEVICE)).mean()

    def compute_score(self, x_flat: torch.Tensor) -> np.ndarray:
        """Window-level score (B,): mean over W*D."""
        return self._error_flat(x_flat).mean(dim=1).detach().cpu().numpy()

    def compute_point_score(self, x_flat: torch.Tensor, W: int, D: int) -> torch.Tensor:
        """Point-level score (B, W): mean error per timestep."""
        return self._error_flat(x_flat).reshape(-1, W, D).mean(dim=2)  # (B, W)

    def compute_dim_score(self, x_flat: torch.Tensor, W: int, D: int) -> np.ndarray:
        """Per-feature score (B, D): mean error per feature across time."""
        return self._error_flat(x_flat).reshape(-1, W, D).mean(dim=1).detach().cpu().numpy()

    # ------------------------------------------------------------------
    # Training (M2N2 adversarial protocol)
    # ------------------------------------------------------------------
    def fit(self, x_train_seq: np.ndarray):
        t0 = time.perf_counter()
        N, W, D = x_train_seq.shape
        self._window = W
        self._n_feat = D
        self.build_detrender(D)

        lr         = self.config.get("lr", 0.001)
        epochs     = self.config.get("epochs", self.config.get("EPOCHS", 10))
        batch_size = self.config.get("batch_size", self.config.get("BATCH_SIZE", 64))

        x_flat = torch.from_numpy(x_train_seq.reshape(N, -1).astype(np.float32))
        loader = DataLoader(TensorDataset(x_flat), batch_size=batch_size, shuffle=True)

        # Two separate optimisers (M2N2 protocol — both optimise full model)
        opt1 = optim.Adam(self.model_obj.parameters(), lr=lr)
        opt2 = optim.Adam(self.model_obj.parameters(), lr=lr)

        for epoch in range(1, epochs + 1):
            epoch_l1 = epoch_l2 = 0.0
            for (b,) in loader:
                b = b.to(DEVICE)

                # -- Phase 1: AE1 objective --
                z   = self.model_obj.encoder(b)
                w1  = self.model_obj.decoder1(z)
                w2p = self.model_obj.decoder2(self.model_obj.encoder(w1))
                opt1.zero_grad()
                loss1 = (1 / epoch) * F.mse_loss(b, w1) + (1 - 1 / epoch) * F.mse_loss(b, w2p)
                loss1.backward()
                opt1.step()
                epoch_l1 += loss1.item()

                # -- Phase 2: AE2 objective --
                z   = self.model_obj.encoder(b)
                w2  = self.model_obj.decoder2(z)
                w2p = self.model_obj.decoder2(self.model_obj.encoder(self.model_obj.decoder1(z)))
                opt2.zero_grad()
                loss2 = (1 / epoch) * F.mse_loss(b, w2) - (1 - 1 / epoch) * F.mse_loss(b, w2p)
                loss2.backward()
                opt2.step()
                epoch_l2 += loss2.item()

            if epoch == 1 or epoch % max(1, epochs // 5) == 0:
                n = len(loader)
                print(f"    [USAD] Epoch {epoch}/{epochs} | L1={epoch_l1/n:.6f}  L2={epoch_l2/n:.6f}")

        self.model_obj.eval()
        self.train_s = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    @torch.no_grad()
    def score(self, x_seq: np.ndarray) -> ScoreResult:
        self.model_obj.eval()
        N, W, D = x_seq.shape
        x_flat = torch.from_numpy(x_seq.reshape(N, -1).astype(np.float32))
        scores, dims = [], []
        for i in range(0, N, 256):
            b = x_flat[i:i + 256].to(DEVICE)
            scores.append(self.compute_point_score(b, W, D).cpu().numpy())
            dims.append(self.compute_dim_score(b, W, D))
        return ScoreResult(np.concatenate(scores), np.concatenate(dims))

    @torch.no_grad()
    def point_scores(self, x_seq: np.ndarray) -> np.ndarray:
        """One score per timestep, `A = E.mean(dim=2)` in the reference."""
        self.model_obj.eval()
        N, W, D = x_seq.shape
        x_flat = torch.from_numpy(x_seq.reshape(N, -1).astype(np.float32)).to(DEVICE)
        return self.compute_point_score(x_flat, W, D).cpu().numpy()

    # ------------------------------------------------------------------
    # TTA Update — M2N2 protocol, applied to USAD
    # Reference: reference/M2N2/Exp/MLP.py  online()  lines 183-217 (M2N2 has an online
    # loop only for its MLP):
    #   tau    = init_thr                # frozen; supplied by the strategy
    #   ytilde = (A >= tau)              # (B, W) point-level prediction
    #   mask   = (ytilde == 0)           # select predicted normals
    #   loss   = (A * mask).mean()       # mean over all B*W points, masked ones as 0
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

        # Eval mode is this project's choice, not the reference's. M2N2's online loop
        # (`reference/M2N2/Exp/MLP.py:173-217`) never calls eval() or train(), so its
        # model adapts in PyTorch's default train mode; its MLP has no dropout or batch
        # norm, so there the mode changes nothing. Here it keeps dropout from perturbing
        # the adaptation step.
        self.model_obj.eval()
        N, W, D = x_batch.shape
        x_flat = torch.from_numpy(x_batch.reshape(N, -1).astype(np.float32)).to(DEVICE)

        # Point-level anomaly scores (B, W)
        A = self.compute_point_score(x_flat, W, D)

        # Broadcast window mask (B,) → (B, W)
        mask_t = torch.from_numpy(mask_np).to(DEVICE)
        if mask_t.ndim == 1:
            mask_2d = mask_t.unsqueeze(1).expand_as(A).float()
        else:
            mask_2d = mask_t.float().reshape_as(A)

        # `(A * mask).mean()` — over every timestep in the batch, not only the selected
        # ones (`reference/M2N2/Exp/MLP.py:215`). Dividing by the selection instead makes
        # the step size independent of how much of the batch was usable, which is a
        # different learning rate schedule from the one the method specifies.
        optimizer.zero_grad()
        loss = (A * mask_2d).mean()
        loss.backward()
        optimizer.step()

        self.model_obj.eval()
