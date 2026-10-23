"""Recurrent (LSTM/GRU) autoencoder for multivariate time-series anomaly detection.

One shared implementation, parametrised by the recurrent layer (`nn.LSTM` or `nn.GRU`),
backs both registry entries: `ae_lstm` (the model this module is named for) and `ae_gru`,
its sibling. They differ only in which `nn.RNNBase` subclass they build and their own
params dataclass (`LSTMAEParams`/`GRUAEParams`); the reconstruction, scoring, calibration
and TTA code below is identical for both.

Architecture (`reference/M2N2/models/LSTMEncDec.py`), LSTM case:
  Encoder: LSTM(n_feat → hidden), num_layers=3, dropout=0.1
  Decoder: LSTM(n_feat → hidden), same num_layers, fed its own previous output
  Output:  Linear(hidden → n_feat), the sequence reversed before it is returned
GRU swaps the recurrent layer only — same autoregressive zero-start decoder, same
reversed-sequence output. Not a port of any paper for the GRU case (M2N2 ships no GRU
encoder-decoder); this project's own design, reusing the LSTM sibling's conventions. GRU
carries no separate cell state (`hidden` is a plain tensor, not an `(h, c)` pair) — the only
place that matters is `representations()`, which branches on it.

Scoring (Malhotra et al. 2016, Sec 2.2 — paper over M2N2's own port):
  1. Reconstruction error is the ABSOLUTE difference, e(i) = |x(i) - x'(i)|. M2N2's own
     `Exp/LSTMEncDec.py:161` squares it instead (`F.mse_loss(..., reduction='none')`) — a
     divergence from its own cited method this project doesn't follow.
  2. After training, compute mu and Sigma of per-point |error| on the held-out validation
     split (Malhotra's v_N1; M2N2 uses the training set — also not followed, same reason).
  3. At inference, anomaly score = Mahalanobis distance: (e-μ)ᵀ Σ⁻¹ (e-μ), the full quadratic
     form (M2N2's `Exp/LSTMEncDec.py:141` keeps only Σ⁻¹'s diagonal — also not followed)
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
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from tsad.config import DEVICE, TrainConfig, TTAConfig
from tsad.detectors.base import Detector, ScoreResolution, ScoreResult


class _Decoder(nn.Module):
    """One recurrent step in feature space, plus the linear head that emits the next value."""

    def __init__(self, rnn_cls, n_feat: int, hidden: int, n_layers: int, dropout: float):
        super().__init__()
        self.rnn = rnn_cls(n_feat, hidden, n_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden, n_feat)

    def forward(self, x: torch.Tensor, hidden):
        out, hidden = self.rnn(x, hidden)
        return self.fc(out), hidden


class RecurrentAutoencoder(nn.Module):
    """Malhotra's LSTM encoder-decoder, as `reference/M2N2/models/LSTMEncDec.py:79-90`,
    parametrised by the recurrent layer so the GRU sibling detector reuses the same forward
    pass (GRU carries no separate cell state, but the loop below only ever forwards
    `hidden` opaquely between encoder and decoder — nothing here unpacks its shape).

    The encoder reads the window and hands over its state. The decoder starts from a zero
    vector in feature space, and each step's output becomes the next step's input, so the
    model must carry the window in its state rather than read it again. The collected
    sequence is reversed before it is returned: the decoder emits the window backwards,
    which is what makes the last timestep the easiest one to reconstruct and the first the
    hardest.
    """

    def __init__(self, rnn_cls, n_feat: int, hidden: int = 128, n_layers: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        d = dropout if n_layers > 1 else 0.0
        self.encoder = rnn_cls(n_feat, hidden, n_layers, batch_first=True, dropout=d)
        self.reconstruct_decoder = _Decoder(rnn_cls, n_feat, hidden, n_layers, d)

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


class RecurrentAEDetector(Detector):
    """Backs both `ae_lstm` and `ae_gru`; `rnn_cls` and `log_tag` are the only things the
    two registry entries pass differently (see `tsad/detectors/registry.py`)."""

    score_resolution = ScoreResolution.TIMESTEP

    def __init__(self, model_name: str, n_feat: int, params, train: TrainConfig,
                 tta: TTAConfig, rnn_cls, log_tag: str):
        super().__init__(model_name, params, train, tta)
        self.model_obj = RecurrentAutoencoder(
            rnn_cls,
            n_feat=n_feat,
            hidden=params.hidden,
            n_layers=params.n_layers,
            dropout=params.dropout,
        )
        self.model_obj.to(DEVICE)
        self.is_adaptive = True
        self._log_tag = log_tag

        # Mahalanobis statistics (fitted after training)
        self.error_mu: np.ndarray | None = None   # (C,)
        self.error_ic: np.ndarray | None = None   # (C, C)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _point_errors(self, x: torch.Tensor) -> torch.Tensor:
        """Plain squared error, `A = E.mean(dim=2)` (B, L) — the M2N2 TTA convention, not
        the Mahalanobis distance `compute_score` uses for the reported score."""
        return ((x - self._reconstruct(x)) ** 2).mean(dim=2)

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
        # Full quadratic form, with Sigma^-1's cross-feature terms. M2N2's own
        # `Exp/LSTMEncDec.py:141` writes "TC,CC,TC->T", which keeps only the diagonal; Malhotra's
        # definition (paper over code) is r' Sigma^-1 r.
        return np.einsum("NC,CD,ND->N", r, self.error_ic, r)   # (N,)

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
    def fit(self, x_train_seq: np.ndarray, x_val: np.ndarray = None):
        self.fit_reconstruction(x_train_seq, self._log_tag, optimizer_cls=optim.Adam, x_val=x_val)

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
        errors_np = self.batched(
            x_val, lambda b: self._recon_error_tensor(b, self._reconstruct(b)).cpu().numpy())
        N, L, C = errors_np.shape
        flat = errors_np.reshape(N * L, C)

        self.error_mu = flat.mean(axis=0)                      # (C,)
        cov = np.cov(flat.T)                                   # (C, C)
        self.error_ic = (np.array([[1.0 / (cov.item() + 1e-10)]]) if C == 1
                         else np.linalg.pinv(cov))
        print(f"    [{self._log_tag}] Mahalanobis stats from {N * L} validation points "
              f"| mu norm={np.linalg.norm(self.error_mu):.4f}")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _reconstruct(self, b: torch.Tensor) -> torch.Tensor:
        """Detrend in, reconstruct, trend back — so the error is on the original scale —
        inside CANDI's side-networks when they are attached."""
        return self.reconstruct_through(self.model_obj, b)

    @torch.no_grad()
    def representations(self, x_seq) -> np.ndarray:
        """The encoder's last-layer final hidden state, L2-normalised: the state it hands
        the decoder, so the whole window is summarised in it. CANDI defines FPM's space
        only for its own backbones (`reference/CANDI/models/mlp/modeling_mlp.py:60-72`,
        encoder output); this is the recurrent counterpart, a choice of this project.

        LSTM hands back an `(h, c)` pair; GRU hands back `h` alone — branch on which, don't
        assume the tuple shape."""
        self.model_obj.eval()
        x = torch.as_tensor(np.asarray(x_seq, dtype=np.float32)).to(DEVICE)
        _, hidden = self.model_obj.encoder(self.detrend(self.side_in(x)))
        h = hidden[0] if isinstance(hidden, tuple) else hidden
        return F.normalize(h[-1], p=2, dim=1).cpu().numpy()

    @torch.no_grad()
    def point_scores(self, x_seq: np.ndarray) -> np.ndarray:
        """One score per timestep, the Mahalanobis distance `score` reports before it is averaged per window, so the update gate
        and the thresholds share one scale. The update loss stays the plain squared error of `_point_errors`."""
        self.model_obj.eval()
        return self.batched(x_seq, lambda b: self.compute_score(b, self._reconstruct(b)))

    @torch.no_grad()
    def score(self, x_seq: np.ndarray) -> ScoreResult:
        self.model_obj.eval()

        def step(b):
            recon = self._reconstruct(b)
            return self.compute_score(b, recon), self.compute_dim_score(b, recon)

        scores, dims = self.batched(x_seq, step)
        return ScoreResult(scores, dims)

    # ------------------------------------------------------------------
    # TTA Update — M2N2 protocol
    # Reference: reference/M2N2/Exp/MLP.py  online()  lines 183-217, the only online
    # loop M2N2 ships. The gate reads the Mahalanobis score (`point_scores`); the loss is plain MSE
    # (not Mahalanobis) for stable gradient flow.
    #   Updates only on windows flagged as "normal" (mask == True).
    # ------------------------------------------------------------------
    def update(self, x_batch: np.ndarray, mask: np.ndarray, optimizer=None) -> None:
        # disable_cudnn=True: eval-mode is this project's choice (keeps dropout from
        # perturbing the adaptation step), but a CUDA cudnn LSTM/GRU refuses to backward
        # through a forward it ran in eval mode; forcing the generic path for this call
        # only sidesteps that without changing the computed gradient.
        self.masked_tta_update(x_batch, mask, optimizer, self._point_errors, disable_cudnn=True)
