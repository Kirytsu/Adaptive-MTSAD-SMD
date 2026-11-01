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

Scoring: the squared reconstruction error averaged over features, one value per timestep —
the same quantity as the MLP's score and as the update loss, so the gate, the thresholds and
the adaptation all read one scale. M2N2's own `Exp/LSTMEncDec.py:161` also squares the error
(`F.mse_loss(..., reduction='none')`). Malhotra et al. 2016 (Sec 2.2) score the Mahalanobis
distance of the absolute error instead; this project followed that until 2026-10-26 and
dropped it for the single scale (user decision).

TTA Update (M2N2's online loop, `reference/M2N2/Exp/MLP.py:183-217`, applied here;
M2N2 has no online loop for its LSTM encoder-decoder):
  - Minimise point-level MSE only on timesteps classified as "normal" (mask=True).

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

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _point_errors(self, x: torch.Tensor) -> torch.Tensor:
        """Plain squared error, `A = E.mean(dim=2)` (B, L): the score and the update loss."""
        return ((x - self._reconstruct(x)) ** 2).mean(dim=2)

    # ------------------------------------------------------------------
    # Scoring API
    # ------------------------------------------------------------------
    def compute_score(self, x: torch.Tensor, recon: torch.Tensor) -> np.ndarray:
        """Per-timestep squared error averaged over features, shape (B, L).

        M2N2 reports one score per timestep (`reference/M2N2/Exp/LSTMEncDec.py:138-140`,
        `anomaly_scores` indexed by T = B*L), so this returns the same quantity rather
        than a window mean of it.
        """
        return ((x - recon) ** 2).mean(dim=2).detach().cpu().numpy()

    def compute_dim_score(self, x: torch.Tensor, recon: torch.Tensor) -> np.ndarray:
        """Per-feature score (B, C): mean squared error across time."""
        return ((x - recon) ** 2).mean(dim=1).detach().cpu().numpy()

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(self, x_train_seq: np.ndarray, x_val: np.ndarray = None):
        self.fit_reconstruction(x_train_seq, self._log_tag, optimizer_cls=optim.Adam, x_val=x_val)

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
        """One score per timestep, the squared error `score` reports before it is averaged per window, so the update gate
        and the thresholds share one scale."""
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
    # loop M2N2 ships. The gate (`point_scores`) and the loss are the same squared error.
    #   Updates only on windows flagged as "normal" (mask == True).
    # ------------------------------------------------------------------
    def update(self, x_batch: np.ndarray, mask: np.ndarray, optimizer=None) -> None:
        # disable_cudnn=True: eval-mode is this project's choice (keeps dropout from
        # perturbing the adaptation step), but a CUDA cudnn LSTM/GRU refuses to backward
        # through a forward it ran in eval mode; forcing the generic path for this call
        # only sidesteps that without changing the computed gradient.
        self.masked_tta_update(x_batch, mask, optimizer, self._point_errors, disable_cudnn=True)
