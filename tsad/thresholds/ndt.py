"""NDT: nonparametric dynamic thresholding, ported from Hundman et al.'s own
code (`github.com/khundman/telemanom`, `telemanom/errors.py`; vendored read-only as
`reference/telemanom`), not just their paper's prose. The two disagree in places, and where the paper's prose is the looser
description of what the code runs, the code is the more complete spec.

Read against `telemanom/errors.py` directly, and run against it in
`tests/test_ndt_dspot_against_reference.py`: the batch-cadence recompute, the EWMA formula, the
guardrailed z-search and its fallback, the error-buffer padding, the inverted-channel (drop)
detection and, in `finalize`, the per-window pruning against the window's own highest unflagged
value (`Errors.process_batches`, `ErrorWindow.prune_anoms`) are all ported. Not ported: the magnitude-relative gate against the raw channel's own value
range (`compare_to_epsilon`'s `sd_e_s > 0.05 * sd_values` check and its siblings,
`errors.py:338-343`) — this project's `ThresholdPolicy` only ever sees the anomaly score stream, and
the constants are in the units of one channel's absolute error, not of a squared error averaged
over many channels; left out on purpose (decided 2026-10-12); and the first-window LSTM-lag
warm-up patch, which has no analogue since this project's NDT is never fed raw LSTM prediction error.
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
        self._calibration_tail = np.zeros(0)    # the smoothed validation values the first window starts from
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
        self._calibration_tail = np.asarray(smoothed[-self.window:], dtype=np.float64)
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
            # a lone flagged point is not a sequence (`errors.py:304`)
            n_seq = sum(1 for a, b in get_anomaly_segments(mask) if b - a > 1)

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
        """The reported decisions: `telemanom`'s batch loop over the whole stream
        (`Errors.process_batches`, `errors.py:111-153`).

        At the end of each `ndt_batch_size` batch the trailing `ndt_window` smoothed values form
        a window (the calibration tail first, then the stream). In it, in both directions, the
        epsilon is searched afresh, every point at or above it is padded `error_buffer`
        positions each side, and only the batch's own points are kept (`compare_to_epsilon`,
        `errors.py:324-384`). Each direction's flagged stretches are then pruned against this
        window's highest value that is flagged neither now nor by an earlier window
        (`prune_anoms`, `errors.py:386-435`), and the two directions are united. An exceedance
        in an earlier batch can pad into this one; a later batch's cannot reach back.

        Where this differs from `telemanom`: its guards against the raw channel's scale
        (`errors.py:338-343`) and its first-window ignore (`errors.py:262-267,355-357`) need
        the raw telemetry, which a score policy never sees; and `telemanom`'s last window
        skips up to `batch_size - 1` points when the stream is not a whole number of batches,
        where a final short batch is evaluated here like any other. Lone flagged points are
        dropped at the end, as `telemanom` drops them from its reported sequences."""
        n = len(predictions)
        series = np.concatenate([self._calibration_tail, np.asarray(self._stream[-n:], dtype=np.float64)])
        offset = len(self._calibration_tail)

        flagged = np.zeros(n, dtype=bool)
        for a in range(0, n, self.batch_size):
            b = min(a + self.batch_size, n)
            hi = offset + b
            lo = max(0, hi - self.window)
            window = series[lo:hi]
            first_kept = len(window) - (b - a)

            earlier = np.zeros(len(window), dtype=bool)     # flagged by earlier windows
            start = max(lo, offset)                         # stream positions 0..a-1 sit at offset..offset+a-1
            earlier[start - lo:offset + a - lo] = flagged[start - offset:a]

            mean = float(window.mean())
            window_flags = np.zeros(len(window), dtype=bool)
            for errors in (window, mean + (mean - window)):
                mask = _padded_mask(np.flatnonzero(errors >= self._search(errors)), self.error_buffer, len(window))
                mask[:first_kept] = False
                if not mask.any():
                    continue
                if self.prune:
                    rest = errors[~(earlier | mask)]
                    mask = prune_sequences(errors, mask, self.pruning,
                                           nominal_max=float(rest.max()) if rest.size else -1e6)
                window_flags |= mask
            flagged[a:b] = window_flags[first_kept:]
        # What `telemanom` reports are the sequences of consecutive flagged points, and a lone point is
        # not one (`errors.py:157-160`).
        for start, end in get_anomaly_segments(flagged):
            if end - start == 1:
                flagged[start] = False
        return flagged.astype(np.int32)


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


def prune_sequences(errors: np.ndarray, predictions: np.ndarray, p: float,
                    nominal_max: float | None = None) -> np.ndarray:
    """`telemanom`'s `ErrorWindow.prune_anoms` (`errors.py:386-435`): drop sequences whose
    maxima form a shallow descent.

    The maxima of the flagged sequences (a lone flagged point is not a sequence,
    `errors.py:304,375`) are sorted descending with the window's highest unflagged value
    appended, `nominal_max`, by default the highest of `errors` where nothing is flagged.
    Walking down that list, a relative step of `p` or more clears everything marked so far,
    those sequences stay flagged; a smaller step marks the sequence at that rung; whatever is
    still marked when the walk ends is reclassified as normal. With no sequence at all the
    flags are returned unchanged; with some left, flagged points outside every remaining
    sequence are dropped with them (`errors.py:427-435`).
    """
    predictions = np.asarray(predictions)
    spans = [(a, b) for a, b in get_anomaly_segments(predictions) if b - a > 1]
    if not spans:
        return predictions

    maxima = np.array([errors[a:b].max() for a, b in spans])
    if nominal_max is None:
        nominal = errors[predictions == 0]
        nominal_max = float(nominal.max()) if len(nominal) else 0.0
    descending = np.append(np.sort(maxima)[::-1], nominal_max)

    marked: list[int] = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(len(descending) - 1):
            if (descending[i] - descending[i + 1]) / descending[i] < p:
                marked.extend(int(j) for j in np.flatnonzero(maxima == descending[i]))
            else:
                marked = []

    kept = np.zeros_like(predictions)
    for index, (a, b) in enumerate(spans):
        if index not in set(marked):
            kept[a:b] = 1
    return kept
