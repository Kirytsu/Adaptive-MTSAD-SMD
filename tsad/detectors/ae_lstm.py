"""
LSTM-based Encoder-Decoder for multivariate time-series anomaly detection.

Architecture (`reference/M2N2/models/LSTMEncDec.py`):
  Encoder: LSTM(n_feat → hidden), num_layers=3, dropout=0.1
  Decoder: LSTM(n_feat → hidden), num_layers=3, fed its own previous output
  Output:  Linear(hidden → n_feat), the sequence reversed before it is returned

Scoring (Malhotra et al. 2016, Sec 2.2 — paper over M2N2's own port):
  1. Reconstruction error is the ABSOLUTE difference, e(i) = |x(i) - x'(i)|. M2N2's own
     `Exp/LSTMEncDec.py:161` squares it instead (`F.mse_loss(..., reduction='none')`) — a
     divergence from its own cited method this project doesn't follow.
  2. After training, compute mu and Sigma of per-point |error| on the held-out validation
     split (Malhotra's v_N1; M2N2 uses the training set — also not followed, same reason).
  3. At inference, anomaly score = Mahalanobis distance: (e-μ)ᵀ Σ⁻¹ (e-μ)
  4. This accounts for correlated multi-variate reconstruction errors.

TTA Update (M2N2's online loop, `reference/M2N2/Exp/MLP.py:183-217`, applied here;
M2N2 has no online loop for its LSTM encoder-decoder):
  - Minimise point-level MSE only on timesteps classified as "normal" (mask=True).
  - Uses plain MSE (not Mahalanobis) for stable gradient flow during online updates.

Reference:
  reference/M2N2/Exp/LSTMEncDec.py  (calculate_anomaly_scores; its _process_batch is
  the training step, not a TTA protocol)
  Malhotra et al., "LSTM-based Encoder-Decoder for Multi-sensor Anomaly Detection", 2016.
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


class _Decoder(nn.Module):
    """One LSTM step in feature space, plus the linear head that emits the next value."""

    def __init__(self, n_feat: int, hidden: int, n_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, n_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden, n_feat)

    def forward(self, x: torch.Tensor, hidden):
        out, hidden = self.lstm(x, hidden)
        return self.fc(out), hidden


class LSTMAutoencoder(nn.Module):
    """Malhotra's LSTM encoder-decoder, as `reference/M2N2/models/LSTMEncDec.py:79-90`.

    The encoder reads the window and hands over its state. The decoder starts from a zero
    vector in feature space, and each step's output becomes the next step's input, so the
    model must carry the window in its state rather than read it again. The collected
    sequence is reversed before it is returned: the decoder emits the window backwards,
    which is what makes the last timestep the easiest one to reconstruct and the first the
    hardest.
    """

    def __init__(self, n_feat: int, hidden: int = 128, n_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        d = dropout if n_layers > 1 else 0.0
        self.encoder = nn.LSTM(n_feat, hidden, n_layers, batch_first=True, dropout=d)
        self.reconstruct_decoder = _Decoder(n_feat, hidden, n_layers, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, n_feat = x.shape
        _, hidden = self.encoder(x)

        step = torch.zeros((batch, 1, n_feat), dtype=torch.float, device=x.device)
        steps = []
        for _ in range(length):
            step, hidden = self.reconstruct_decoder(step, hidden)
            steps.append(step)

        reversed_index = torch.arange(length - 1, -1, -1, device=x.device).long()
        return torch.cat(steps, dim=1)[:, reversed_index, :]


class AEExecutor(BaseExecutor):
    score_resolution = "timestep"

    def __init__(self, model_name: str, n_feat: int, config: dict):
        super().__init__(model_name, config)
        self.model_obj = LSTMAutoencoder(
            n_feat=n_feat,
            hidden=config.get("hidden", 128),
            n_layers=config.get("n_layers", 3),
            dropout=config.get("dropout", 0.1),
        )
        self.model_obj.to(DEVICE)
        self.is_adaptive = True

        # Mahalanobis statistics (fitted after training)
        self.error_mu: np.ndarray | None = None   # (C,)
        self.error_ic: np.ndarray | None = None   # (C, C)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _recon_error_tensor(self, x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
        """Element-wise absolute error (B, L, C).

        Malhotra et al. 2016, Sec 2.2: `e(i) = |x(i) - x'(i)|`. M2N2's own re-implementation
        squares it instead (`Exp/LSTMEncDec.py:161`) — a divergence from its own cited
        method this project doesn't follow (paper over code)."""
        return (x - recon).abs()

    def _mahalanobis_scores(self, err_np: np.ndarray) -> np.ndarray:
        """
        Compute Mahalanobis distance scores.
        err_np: (N, C) point-level errors (already reshaped)
        Returns: (N,) scores
        """
        r = err_np - self.error_mu                              # (N, C)
        return np.einsum("NC,CC,NC->N", r, self.error_ic, r)   # (N,)

    # ------------------------------------------------------------------
    # Scoring API
    # ------------------------------------------------------------------
    def compute_score(self, x: torch.Tensor, recon: torch.Tensor) -> np.ndarray:
        """Per-timestep Mahalanobis distance, shape (B, L).

        M2N2 reports one score per timestep (`reference/M2N2/Exp/LSTMEncDec.py:138-140`,
        `anomaly_scores` indexed by T = B*L), so this returns the same quantity rather
        than a window mean of it.
        """
        err = self._recon_error_tensor(x, recon).detach().cpu().numpy()   # (B, L, C)
        B, L, C = err.shape

        if self.error_mu is None or self.error_ic is None:
            raise RuntimeError(
                f"{self.model_name} scores by Mahalanobis distance and has no statistics "
                "yet; calibrate() it on the validation split first."
            )
        flat = err.reshape(B * L, C)
        return self._mahalanobis_scores(flat).reshape(B, L)   # (B, L)

    def compute_dim_score(self, x: torch.Tensor, recon: torch.Tensor) -> np.ndarray:
        """Per-feature score (B, C): mean absolute error across time."""
        return self._recon_error_tensor(x, recon).mean(dim=1).detach().cpu().numpy()

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(self, x_train_seq: np.ndarray):
        t0 = time.perf_counter()
        _, self._window, self._n_feat = x_train_seq.shape
        self.build_detrender(self._n_feat)
        lr = self.config.get("lr", 0.001)
        epochs = self.config.get("epochs", self.config.get("EPOCHS", 10))
        batch_size = self.config.get("batch_size", self.config.get("BATCH_SIZE", 64))
        opt = optim.Adam(self.model_obj.parameters(), lr=lr,
                         weight_decay=self.config.get("weight_decay", 0.0))

        x = torch.from_numpy(x_train_seq.astype(np.float32))
        loader = DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=True)

        for epoch in range(epochs):
            self.model_obj.train()
            epoch_loss = 0.0
            for (b,) in loader:
                b = b.to(DEVICE)
                opt.zero_grad()
                loss = F.mse_loss(self.model_obj(b), b)
                loss.backward()
                opt.step()
                epoch_loss += loss.item()
            if epoch == 0 or (epoch + 1) % max(1, epochs // 5) == 0:
                print(f"    [LSTM-AE] Epoch {epoch+1}/{epochs} | Loss: {epoch_loss/len(loader):.6f}")

        self.model_obj.eval()
        self.train_s = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------
    @torch.no_grad()
    def calibrate(self, x_val: np.ndarray) -> None:
        """Fit the Mahalanobis statistics on held-out data.

        M2N2 fits them on the training set (`reference/M2N2/Exp/LSTMEncDec.py:126-130`),
        where the errors are the ones the optimizer already minimised — Malhotra fits them
        on a held-out normal split (v_N1, 2016 Section 3), which is what this does.
        """
        self.model_obj.eval()
        x = torch.from_numpy(x_val.astype(np.float32))
        errors = []
        for i in range(0, len(x), 256):
            b = x[i:i + 256].to(DEVICE)
            recon = self._reconstruct(b)
            errors.append(self._recon_error_tensor(b, recon).cpu().numpy())

        errors_np = np.concatenate(errors, axis=0)             # (N, L, C)
        N, L, C = errors_np.shape
        flat = errors_np.reshape(N * L, C)

        self.error_mu = flat.mean(axis=0)                      # (C,)
        cov = np.cov(flat.T)                                   # (C, C)
        self.error_ic = (np.array([[1.0 / (cov.item() + 1e-10)]]) if C == 1
                         else np.linalg.pinv(cov))
        print(f"    [LSTM-AE] Mahalanobis stats from {N * L} validation points "
              f"| mu norm={np.linalg.norm(self.error_mu):.4f}")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _reconstruct(self, b: torch.Tensor) -> torch.Tensor:
        """Detrend in, reconstruct, trend back — so the error is on the original scale —
        inside CANDI's side-networks when they are attached."""
        return self.side_out(self.retrend(self.model_obj(self.detrend(self.side_in(b)))))

    @torch.no_grad()
    def representations(self, x_seq) -> np.ndarray:
        """The encoder's last-layer final hidden state, L2-normalised: the state it hands
        the decoder, so the whole window is summarised in it. CANDI defines FPM's space
        only for its own backbones (`reference/CANDI/models/mlp/modeling_mlp.py:60-72`,
        encoder output); this is the LSTM counterpart, a choice of this project."""
        self.model_obj.eval()
        x = torch.as_tensor(np.asarray(x_seq, dtype=np.float32)).to(DEVICE)
        _, (h, _) = self.model_obj.encoder(self.detrend(self.side_in(x)))
        return F.normalize(h[-1], p=2, dim=1).cpu().numpy()

    @torch.no_grad()
    def point_scores(self, x_seq: np.ndarray) -> np.ndarray:
        """One score per timestep, `A = E.mean(dim=2)` in the reference."""
        self.model_obj.eval()
        x = torch.from_numpy(x_seq.astype(np.float32))
        out = []
        for i in range(0, len(x), 256):
            b = x[i:i + 256].to(DEVICE)
            out.append(((b - self._reconstruct(b)) ** 2).mean(dim=2).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def score(self, x_seq: np.ndarray) -> ScoreResult:
        self.model_obj.eval()
        x = torch.from_numpy(x_seq.astype(np.float32))
        scores, dims = [], []
        for i in range(0, len(x), 256):
            b = x[i:i + 256].to(DEVICE)
            recon = self._reconstruct(b)
            scores.append(self.compute_score(b, recon))
            dims.append(self.compute_dim_score(b, recon))
        return ScoreResult(np.concatenate(scores), np.concatenate(dims))

    # ------------------------------------------------------------------
    # TTA Update — M2N2 protocol
    # Reference: reference/M2N2/Exp/MLP.py  online()  lines 183-217, the only online
    # loop M2N2 ships. Uses plain MSE (not Mahalanobis) for stable gradient flow.
    #   Updates only on windows flagged as "normal" (mask == True).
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
        x = torch.from_numpy(x_batch.astype(np.float32)).to(DEVICE)
        recon = self._reconstruct(x)

        # Point-level MSE (B, L) — use raw MSE, not Mahalanobis, for stability
        A = ((x - recon) ** 2).mean(dim=2)  # (B, L)

        # Broadcast window mask (B,) → (B, L)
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
