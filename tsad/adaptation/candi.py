"""CANDI: curate what is safe to learn from, then learn it in a side-network.

Port of `reference/CANDI/tta/candi/adapter_candi.py`. Two halves, and the paper's ablation
is the reason both ship together — mining without SANA degrades:

1. **False-positive mining.** Reference sets are built once from the validation split: the
   top `anomaly_ratio` percent of scores are *hard*, the inter-quartile band is *moderate*.
   A test window joins a set when the squared Mahalanobis distance between its latent
   representation and any reference representation falls below `chi2.ppf(0.05, df=latent)`,
   and when its score sits on the matching side of the threshold — above for hard, below
   for moderate.
2. **SANA.** The detector is frozen; two side-networks learn instead, one shaping the input
   and one correcting the output: `recon = model(x + sana_in(x))`, then
   `recon = recon - sana_out(recon)`, against plain MSE.

Updates are buffered: samples accumulate until `min_samples`, then `steps` optimizer steps
run and the buffer clears. Hard and moderate buffer independently.

Two quirks of the reference, both reproduced deliberately. `adapter_candi.py:215-216`
computes the inter-quartile mask for moderate candidates and immediately overwrites it
with `scores < threshold`, so the band only shapes the reference set, never the admission
test. And the adapter indexes the test labels, but only to count how many anomalies it
admitted — never to decide anything.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.stats import chi2

from tsad.config import CandiConfig

from .base import TTAStrategy, TTAUpdateResult, clipped_sgd
from .sana import SANA


class ReferenceSets:
    """The hard and moderate reference windows, and the metric that admits new ones."""

    def __init__(self, hard_indices, moderate_indices, representations, cov_inv):
        self.hard_indices = hard_indices
        self.moderate_indices = moderate_indices
        self.representations = representations
        self.cov_inv = cov_inv

    @classmethod
    def build(cls, val_scores, val_representations, anomaly_ratio: float) -> "ReferenceSets":
        scores = np.asarray(val_scores, dtype=np.float64).ravel()
        representations = np.asarray(val_representations, dtype=np.float64)

        topk = max(1, int(len(scores) * anomaly_ratio / 100))
        hard = np.argpartition(scores, -topk)[-topk:]

        # Inter-quartile band, as `reference/CANDI/tta/candi/adapter_candi.py:143-144`.
        q1, q3 = np.percentile(scores, 25), np.percentile(scores, 75)
        moderate = np.flatnonzero((scores > q1) & (scores < q3))

        # The reference inverts the float32 covariance with `torch.linalg.pinv`
        # (`adapter_candi.py:132-133`), whose default cut-off is relative 128 * eps(float32):
        # directions with under 1.5e-5 of the largest variance are dropped. The latents are
        # L2-normalised and ReLU-clipped, so their covariance is near singular, and keeping
        # those directions (numpy's float64 default cuts at 1e-14) inflates distances and
        # admits 2 to 2.5 times fewer windows than the reference.
        cov = np.cov(representations.T)
        cov_inv = np.linalg.pinv(np.atleast_2d(cov), rtol=128 * np.finfo(np.float32).eps)
        return cls(hard, moderate, representations, cov_inv)

    def distance(self, representations, which: str) -> np.ndarray:
        """Squared Mahalanobis distance from each representation to its nearest `which` reference window."""
        reference = self.representations[
            self.hard_indices if which == "hard" else self.moderate_indices
        ]
        query = np.asarray(representations, dtype=np.float64)
        if len(reference) == 0:
            return np.full(len(query), np.inf)

        # (q - r)' C (q - r) for every pair, expanded into matrix products: the reference's
        # (B, R, D) difference tensor is about 600 MB per batch at SMD's size and its einsum
        # runs minutes per batch on CPU. Right for a covariance that is not symmetric too.
        cov_inv = self.cov_inv
        return ((query @ cov_inv * query).sum(axis=1)[:, None]
                + (reference @ cov_inv * reference).sum(axis=1)[None, :]
                - query @ (cov_inv + cov_inv.T) @ reference.T).min(axis=1)

    def admits(self, representations, which: str, level: float) -> np.ndarray:
        """True where a representation is within the cut-off of some `which` reference window: `chi2(level)`
        with the latent's dimension, as the paper has it."""
        query = np.asarray(representations, dtype=np.float64)
        return self.distance(query, which) < chi2.ppf(level, df=query.shape[1])


class CANDIStrategy(TTAStrategy):
    """Curation plus a side-network. Overrides `update` because the decision needs the
    windows themselves, not only their scores, and because it buffers across batches."""

    def __init__(self, calibration_scores, cfg: CandiConfig, detector, val_inputs,
                 val_scores, threshold: float = None, **kwargs):
        super().__init__(calibration_scores=calibration_scores, threshold=threshold, **kwargs)
        self.cfg = cfg
        self.min_samples = cfg.min_samples
        self.steps = cfg.steps
        self.level = cfg.chi2_level

        # Side-networks first, reference sets second, as the reference does
        # (`adapter_candi.py:109-125`): the validation representations are taken through
        # the freshly attached `sana_in`, the same space the test windows are measured in.
        if cfg.use_sana:
            detector.attach_side_networks(SANA, gating_init=cfg.gating_init)
        # CANDI sets its own curation threshold, and ties it to the same `anomaly_ratio`
        # that defines the hard reference set: the (100 - ratio)th percentile of the
        # validation scores (`reference/CANDI/threshold.py:29-32`, ratio 0.5). It is the
        # method's own parameter, not the reported threshold — those still come from the
        # scenario's policy.
        self.threshold = float(
            threshold if threshold is not None
            else np.percentile(np.asarray(val_scores, dtype=np.float64),
                               100.0 - cfg.anomaly_ratio)
        )
        val_representations = detector.representations(val_inputs)
        self.references = ReferenceSets.build(val_scores, val_representations, cfg.anomaly_ratio)
        self._detector = detector
        self._last_masks = (np.zeros(0, bool), np.zeros(0, bool))
        self._clip_factor = 1.0
        self._buffers: dict[str, list[np.ndarray]] = {"hard": [], "moderate": []}
        self.admitted = {"hard": 0, "moderate": 0}

    # -- curation -------------------------------------------------------
    def curate(self, x_batch, scores, normal=None) -> tuple[np.ndarray, np.ndarray]:
        """(hard mask, moderate mask) for one batch of windows.

        The score side of each test is "above the threshold" for hard and "below it" for
        moderate (`adapter_candi.py:195`, `:216`). `normal`, one flag per window, replaces
        both with an outside decision (S4-gate: the streaming threshold's own call): a
        normal window is a moderate candidate, any other a hard one.
        """
        scores = np.asarray(scores, dtype=np.float64).ravel()
        low = scores < self.threshold if normal is None else np.asarray(normal, dtype=bool)
        high = scores > self.threshold if normal is None else ~low
        if not self.cfg.use_fpm:
            # Without mining, CANDI degenerates to "everything below the threshold",
            # which is the arm its own ablation compares against.
            return np.zeros(len(scores), dtype=bool), low

        representations = self._detector_representations(x_batch)
        hard = np.zeros(len(scores), dtype=bool)
        moderate = np.zeros(len(scores), dtype=bool)
        if self.cfg.use_hard:
            hard = self.references.admits(representations, "hard", self.level) & high
        if self.cfg.use_moderate:
            near = self.references.admits(representations, "moderate", self.level)
            moderate = near | low if self.cfg.moderate_rule == "or" else near & low
        return hard, moderate

    def select(self, scores: np.ndarray):
        """The interface's mask, for reporting: everything either half would admit."""
        hard, moderate = self._last_masks
        return hard | moderate, self.threshold

    def buffered(self, which: str) -> int:
        return sum(len(chunk) for chunk in self._buffers[which])

    # -- the loop -------------------------------------------------------
    def update(self, detector, x_batch, scores, external_mask=None, clip_factor=1.0) -> TTAUpdateResult:
        import time

        self._detector = detector
        self._clip_factor = clip_factor
        scores = np.asarray(scores, dtype=np.float32)
        window_scores = scores.mean(axis=1) if scores.ndim == 2 else scores

        normal = None
        if external_mask is not None:
            # Per-timestep decisions to per-window: a window is normal only if every step is.
            normal = np.asarray(external_mask, dtype=bool)
            normal = normal.all(axis=1) if normal.ndim == 2 else normal
        hard, moderate = self.curate(x_batch, window_scores, normal)
        self._last_masks = (hard, moderate)
        mask = hard | moderate
        selected = int(mask.sum())

        elapsed = 0.0
        for which, selection in (("hard", hard), ("moderate", moderate)):
            if selection.any():
                self._buffers[which].append(np.asarray(x_batch)[selection])
                self.admitted[which] += int(selection.sum())
            if self.buffered(which) >= self.min_samples:
                t0 = time.perf_counter()
                self._run_steps(detector, np.concatenate(self._buffers[which], axis=0), which)
                elapsed += time.perf_counter() - t0
                self._buffers[which] = []

        return TTAUpdateResult(
            elapsed_s=elapsed, threshold=self.threshold, selected_count=selected,
            total_count=len(window_scores), update_mask=mask,
        )

    def summary(self) -> str:
        """The adaptation set, which the paper reports as far smaller than M2N2's."""
        return (f"curated {self.admitted['hard']} hard + {self.admitted['moderate']} "
                f"moderate windows (tau={self.threshold:.6f})")

    def _run_steps(self, detector, batch: np.ndarray, which: str = "moderate") -> None:
        """`cudnn.flags(enabled=False)` works around the same CUDA LSTM/GRU-in-eval-mode
        restriction `Detector.masked_tta_update` disables it for: the backbone is frozen
        (`eval()`) while SANA learns, and cudnn refuses to backward through an RNN held in
        eval mode. It is switched off only for a backbone that holds a recurrent layer; the
        gradient is the same either way, and SANA's Conv1d runs faster with cudnn."""
        optimizer = self.optimizer_for(detector)
        # `grad_clip`, scaled by the gating level when `tta.clip_scale == "level"` (factor 1 otherwise)
        optimizer.clip_norm = self.cfg.grad_clip * self._clip_factor if self.cfg.grad_clip is not None else None
        recurrent = any(isinstance(m, torch.nn.RNNBase) for m in detector.model_obj.modules())
        with torch.backends.cudnn.flags(enabled=not recurrent):
            for _ in range(self.steps):
                optimizer.zero_grad()
                detector.adaptation_loss(batch).backward()
                optimizer.step()

    def optimizer_for(self, detector):
        """SGD with momentum and Nesterov, over whatever is still trainable.

        `reference/CANDI/config.py`: momentum 0.9, Nesterov, weight decay 1e-4 — all applied
        below (`cfg.weight_decay`, `models/optimizer.py:9-16`). The config also declares
        `GRADIENT_CLIP=True, GRADIENT_CLIP_NORM=0.5`, and the CANDI paper states the clip; CANDI's
        own adapter (`tta/candi/adapter_candi.py`) never calls `clip_grad_norm_`. The paper wins:
        `cfg.grad_clip` applies it (`clipped_sgd`). `lr` here (`self.lr`, from `cfg.candi.lr`) is this
        project's own value, not `config.py`'s `BASE_LR=1e-4` default — CANDI's own SMD
        scripts never run at that default either, every one overrides it per machine/alpha
        (`scripts/SMD_*/*.sh`, values 0.001-0.1). With SANA attached, "whatever is still
        trainable" is the two side-networks.
        """
        name = detector.model_name
        if name not in self._optimizers:
            params = [p for p in detector.trainable_parameters() if p.requires_grad]
            self._optimizers[name] = clipped_sgd(
                params, self.cfg.grad_clip, lr=self.lr, momentum=0.9, nesterov=True,
                weight_decay=self.cfg.weight_decay,
            )
        return self._optimizers[name]

    def _detector_representations(self, x_batch) -> np.ndarray:
        return self._detector.representations(x_batch)
