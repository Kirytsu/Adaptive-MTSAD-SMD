"""NDT: nonparametric dynamic thresholding, ported from Hundman et al.'s own
code (`github.com/khundman/telemanom`, `telemanom/errors.py`), not just their paper's
prose — the two disagree in places, and the reference's own code wins by this project's
standing rule (`2026-09-23-the-paper-is-the-truth-over-the-implementation` applies to a
paper vs. its *own vendored* code; here it is the paper's prose that is the looser
description of what the reference actually runs, so the code is the more complete spec).

Verified against `telemanom/errors.py` directly (`spot-dspot-ndt-verification-2026-09-28`
in the vault): the batch-cadence recompute, the EWMA formula, the guardrailed z-search
and its fallback, the error-buffer padding, and the inverted-channel (drop) detection are
all ported. Not ported: the magnitude-relative gate against the raw channel's own value
range (`compare_to_epsilon`'s `sd_e_s > 0.05 * sd_values` check) — this project's
`ThresholdPolicy` interface only ever sees the anomaly score stream, never the underlying
telemetry, and extending that shared interface for one policy's one gate is a bigger,
undecided change than "port NDT"; and the first-window LSTM-lag warm-up patch, which has
no analogue since this project's NDT is never fed raw LSTM prediction error.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from tsad.config import ThresholdConfig
from tsad.evaluation.metrics import get_anomaly_segments

from .base import ThresholdPolicy


class NdtPolicy(ThresholdPolicy):
    """Nonparametric dynamic thresholding (Hundman et al., arXiv:1802.04431).

    Errors are EWMA-smoothed (pandas' `adjust=True` formula, exactly), then over a
    sliding window of `cfg.ndt_window` values a z is chosen to maximise

        (dmu/mu + dsigma/sigma) / (n_seq^2 + n_above)

    subject to `telemanom`'s own guardrails (at most 5 sequences, fewer than half the
    window flagged) — rejecting a low z that would "win" only by flagging almost
    everything. The search reruns once per `cfg.ndt_batch_size` points, not on every one
    (`errors.py`'s own `ErrorWindow` cadence), and falls back to z=12 exactly as the
    reference code does when no candidate survives the guardrails — which is not the
    same number the paper's prose states (z up to 10.0); the code is what is ported here.
    A flagged point is padded by `cfg.ndt_error_buffer` positions each side before it
    becomes part of the final prediction (in `finalize`), and the whole pipeline runs a second time on
    the error reflected around its own window mean, so a sustained *drop* is caught too.
    Pruning (`cfg.ndt_pruning`) then reclassifies every anomalous sequence whose maximum
    is not far enough below its predecessor's; Hundman reports precision falling from
    87.5% to 48.9% without it, so it is not optional.

    NDT has no risk parameter, so `cfg.target_fpr` is not propagated into it. That exemption is
    a property of the method: nothing in it takes a false-alarm rate.
    """

    name = "ndt"
    streaming = True
    # telemanom's own code (`errors.py:241-242,285`): `sd_lim = 12.0`,
    # `np.arange(2.5, sd_lim, 0.5)` — up to 11.5, not the paper's stated 10.0.
    SD_LIM = 12.0
    Z_CANDIDATES = np.arange(2.5, SD_LIM, 0.5)

    def __init__(self, cfg: ThresholdConfig):
        super().__init__(cfg)
        self.window = int(cfg.ndt_window)
        self.pruning = float(cfg.ndt_pruning)
        self.alpha = 2.0 / (int(cfg.ndt_smoothing_span) + 1.0)
        self.batch_size = int(cfg.ndt_batch_size)
        self.error_buffer = int(cfg.ndt_error_buffer)
        self.prune = True
        self._buffer: deque[float] = deque(maxlen=self.window)
        # EWMA accumulators for pandas' `adjust=True` recursion: smoothed_t = s_t / d_t.
        self._s = 0.0
        self._d = 0.0
        self._stream: list[float] = []          # smoothed values seen, for pruning
        self._trace_eps: list[float] = []       # epsilon in force at each point
        self._trace_inv: list[float] = []       # epsilon_inv in force at each point
        self._trace_mean: list[float] = []      # window mean in force at each point
        self._since_search = 0
        self.epsilon: float | None = None
        self.epsilon_inv: float | None = None
        self._window_mean: float | None = None

    def _ewma_step(self, value: float) -> float:
        """One step of pandas' `Series.ewm(alpha=..., adjust=True).mean()` recursion:
        `s_t = x_t + (1-a)*s_{t-1}`, `d_t = 1 + (1-a)*d_{t-1}`, smoothed = s_t/d_t. Not the
        same as a plain recursive filter — it under-weights early points less, which is
        exactly what `telemanom/errors.py:58`'s batch call does over the whole series."""
        self._s = float(value) + (1.0 - self.alpha) * self._s
        self._d = 1.0 + (1.0 - self.alpha) * self._d
        return self._s / self._d

    def calibrate(self, val_scores, test_scores=None, test_labels=None) -> float:
        val = np.asarray(val_scores, dtype=np.float64).ravel()
        smoothed = np.fromiter((self._ewma_step(v) for v in val), dtype=np.float64, count=len(val))
        self._buffer = deque(smoothed[-self.window:], maxlen=self.window)
        self._stream = []
        self._trace_eps = []
        self._trace_inv = []
        self._trace_mean = []
        self._since_search = 0
        self.epsilon, self.epsilon_inv = self._search_both()
        return self._set(self.epsilon)

    def _search_both(self) -> tuple[float, float]:
        errors = np.asarray(self._buffer, dtype=np.float64)
        self._window_mean = float(np.mean(errors))
        errors_inv = self._window_mean + (self._window_mean - errors)
        return self._search(errors), self._search(errors_inv)

    def _search(self, errors: np.ndarray) -> float:
        """Hundman's z-search, guardrails included (`errors.py:269-322`)."""
        mu, sigma = float(np.mean(errors)), float(np.std(errors))
        if sigma <= 0:
            return float(np.max(errors))

        n = len(errors)
        best_score, best = -np.inf, mu + self.SD_LIM * sigma   # the code's own fallback
        for z in self.Z_CANDIDATES:
            candidate = mu + z * sigma
            above_idx = np.flatnonzero(errors >= candidate)
            if above_idx.size == 0:
                continue
            mask = _padded_mask(above_idx, self.error_buffer - 1, n)
            n_above = int(mask.sum())
            below = errors[errors < candidate]   # `errors.py:288`: the errors under epsilon
            if below.size == 0:
                continue
            n_seq = len(get_anomaly_segments(mask))

            d_mu = (mu - float(np.mean(below))) / mu if mu else 0.0
            d_sigma = (sigma - float(np.std(below))) / sigma
            score = (d_mu + d_sigma) / (n_seq ** 2 + n_above)

            # telemanom's guardrails (`errors.py:269-322`): at most 5 sequences, under half flagged
            if score >= best_score and n_seq <= 5 and n_above < 0.5 * n:
                best_score, best = score, candidate
        return float(best)

    def update(self, score: float) -> float:
        smoothed = self._ewma_step(float(score))
        self._buffer.append(smoothed)
        self._stream.append(smoothed)
        self._since_search += 1
        if self._since_search >= self.batch_size:
            self.epsilon, self.epsilon_inv = self._search_both()
            self._since_search = 0
        self._current = self.epsilon
        self._trace_eps.append(self.epsilon)
        self._trace_inv.append(self.epsilon_inv)
        self._trace_mean.append(self._window_mean)
        return self.epsilon

    def predict(self, scores) -> tuple[np.ndarray, np.ndarray]:
        """NDT judges the smoothed error, not the raw score, in both directions
        (`errors.py`'s `e_s`/`e_s_inv`). The mask is the point-wise exceedance under the
        threshold in force — what a TTA gate can act on as the stream arrives. The error
        buffer is applied in `finalize`, so the reported prediction cannot depend on how
        the caller chops the stream (a TTA batch of 1 for M2N2, 256 for CANDI)."""
        scores = np.asarray(scores, dtype=np.float64).ravel()
        start = len(self._stream)
        trace = np.fromiter((self.update(s) for s in scores), dtype=np.float64, count=len(scores))
        smoothed = np.asarray(self._stream[start:], dtype=np.float64)
        trace_inv = np.asarray(self._trace_inv[start:], dtype=np.float64)
        means = np.asarray(self._trace_mean[start:], dtype=np.float64)
        inv_smoothed = means + (means - smoothed)
        mask = (smoothed >= trace) | (inv_smoothed >= trace_inv)
        return mask.astype(np.int32), trace

    def finalize(self, scores, predictions) -> np.ndarray:
        """Pad, then prune, over the whole stream.

        Padding follows `telemanom`'s batch cadence (`errors.py:347-353`): at the end of each
        `ndt_batch_size` batch, every point of the window up to that batch end is compared
        with the threshold now in force, flagged points are padded `error_buffer` positions
        each side with the padding clipped at the batch end, and only the batch's own points
        are kept. An exceedance in an earlier batch can therefore pad into this one; a later
        batch's cannot reach back.

        Pruning is one pass over the united mask, where `telemanom` prunes each direction
        separately before uniting them (`errors.py:141-148`) — a documented simplification."""
        n = len(predictions)
        smoothed = np.asarray(self._stream[-n:], dtype=np.float64)
        eps = np.asarray(self._trace_eps[-n:], dtype=np.float64)
        eps_inv = np.asarray(self._trace_inv[-n:], dtype=np.float64)
        means = np.asarray(self._trace_mean[-n:], dtype=np.float64)

        padded = np.zeros(n, dtype=bool)
        for a in range(0, n, self.batch_size):
            b = min(a + self.batch_size, n)
            lo = max(0, a - self.error_buffer)
            window = smoothed[lo:b]
            m = means[b - 1]
            hit = np.flatnonzero((window >= eps[b - 1]) | (m + (m - window) >= eps_inv[b - 1]))
            padded[a:b] = _padded_mask(hit, self.error_buffer, b - lo)[a - lo:]
        padded = padded.astype(np.int32)
        if not self.prune:
            return padded
        return prune_sequences(smoothed, padded, self.pruning)


def _padded_mask(indices: np.ndarray, half_width: int, n: int) -> np.ndarray:
    """Every index in `indices`, plus `half_width` positions each side, clipped to
    `[0, n)` (`errors.py`'s own `i + buffer` / `i - buffer` broadcast-and-clip)."""
    mask = np.zeros(n, dtype=bool)
    if indices.size == 0 or half_width < 0:
        mask[indices] = True
        return mask
    offsets = np.arange(-half_width, half_width + 1)
    padded = (indices[:, None] + offsets[None, :]).ravel()
    padded = padded[(padded >= 0) & (padded < n)]
    mask[padded] = True
    return mask


def prune_sequences(errors: np.ndarray, predictions: np.ndarray, p: float) -> np.ndarray:
    """Hundman's pruning: drop sequences whose maxima form a shallow descent.

    The sequence maxima are sorted descending, with the largest nominal value appended.
    Walking down that list, a step-to-step decrease above `p` clears everything marked so
    far — those sequences stay anomalous — and anything still marked when the walk ends is
    reclassified as nominal.
    """
    spans = get_anomaly_segments(predictions)
    if not spans:
        return predictions

    maxima = np.array([errors[a:b].max() for a, b in spans])
    nominal = errors[predictions == 0]
    tail = float(nominal.max()) if len(nominal) else 0.0
    descending = np.append(np.sort(maxima)[::-1], tail)

    marked: list[int] = []
    for i in range(len(descending) - 1):
        drop = (descending[i] - descending[i + 1]) / max(descending[i], 1e-12)
        if drop > p:
            marked = []
        else:
            marked.extend(int(j) for j in np.flatnonzero(maxima == descending[i]))

    kept = predictions.copy()
    for index in set(marked):
        a, b = spans[index]
        kept[a:b] = 0
    return kept
