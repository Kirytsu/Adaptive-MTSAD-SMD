"""The threshold policy interface, and the one false-alarm target.

A policy owns where a threshold starts and how it moves. A scenario selects one; the
predictions and, in S4-gate, the TTA update mask both read it from that same object, so a
run cannot predict with one threshold while gating on another.

Calibration uses the held-out validation split, not the training scores. Training scores
are the quantity the optimizer minimised, so their upper quantile is optimistically tight
and over-fires on test normals. This is a declared divergence from M2N2, which calibrates
on train scores (`reference/M2N2/Exp/Tester.py`), and it follows CANDI, which takes a
percentile of validation scores (`reference/CANDI/threshold.py:32`).

The false-alarm target lives on `ThresholdConfig.target_fpr`, not here — one number,
threaded through every policy's own `cfg`, so a run has exactly one false-positive rate
rather than a constant some policies read and others don't.
"""
from __future__ import annotations

import re

import numpy as np

from tsad.config import ThresholdConfig

# A static config name like "q99" is a claim about `cfg.target_fpr`. This is the only place
# that parses or builds one; `registry.build_policy` checks it against the config.
_Q_NAME = re.compile(r"^q(\d+(?:\.\d+)?)$")


def implied_quantile(target_fpr: float) -> float:
    """The percentile a `target_fpr` implies: 0.01 -> 99, 0.005 -> 99.5."""
    return round((1.0 - target_fpr) * 100, 6)


def quantile_name(target_fpr: float) -> str:
    """The static name that matches `target_fpr`: 0.01 -> "q99", 0.005 -> "q99.5"."""
    return f"q{implied_quantile(target_fpr):g}"


def parse_quantile_name(name: str) -> float | None:
    """The percentile a "qNN" name claims ("q99.5" -> 99.5), or None if it is not one."""
    match = _Q_NAME.match(str(name).strip().lower())
    return float(match.group(1)) if match else None


def is_quantile_name(name: str) -> bool:
    return parse_quantile_name(name) is not None


_DISPLAY_NAMES = {"pot": "POT", "best_f1": "Best F1", "dspot": "DSPOT", "rdspot": "R-DSPOT",
                  "dspot_recal": "R-DSPOT", "peak_fence": "Peak fence", "ndt": "NDT"}   # dspot_recal: the name in older saved runs


def display_name(name: str) -> str:
    """A policy's name as the threshold column and the log print it: "rdspot" -> "R-DSPOT", "q95" stays "q95"."""
    return _DISPLAY_NAMES.get(str(name).strip().lower(), str(name))


def quantile_threshold(scores, target_fpr: float, method: str = "higher") -> float:
    """The (1 - target_fpr) quantile of `scores`. `higher` keeps the admitted rate at or
    below the target: a lower-interpolated quantile can sit below a calibration score and
    let it through."""
    return float(np.quantile(scores, 1.0 - target_fpr, method=method))


class ThresholdPolicy:
    """Base policy: calibrate once, then stay put.

    Subclasses override `calibrate` to supply the initial value, `update` if the
    threshold evolves during the stream, and `finalize` if predictions need a pass over
    the whole sequence. Callers see `calibrate`, `initial`, `current`, `update`,
    `predict` and `finalize`.
    """

    name = "abstract"
    # True when calibration consumes test labels, i.e. the row is a ceiling, not a method.
    supervised = False
    # True when the threshold moves during the stream.
    streaming = False
    # Timing, measured by the caller (`experiments/policies.py`) and the recalibrating policy: seconds spent
    # calibrating on the validation split, and, for a policy that refits itself, the refit seconds and count (None: it does not).
    calibrate_s = 0.0
    recal_s = 0.0
    recalibrations = None
    # A refitting policy's attempts by outcome and trigger (`RDspotPolicy.recal_counts`); None: it does not refit.
    recal_counts = None

    def __init__(self, cfg: ThresholdConfig):
        self.cfg = cfg
        self._initial: float | None = None
        self._current: float | None = None

    # -- calibration ----------------------------------------------------
    def calibrate(self, val_scores, test_scores=None, test_labels=None) -> float:
        """Fix the initial threshold from the validation split. Returns it."""
        raise NotImplementedError

    def _set(self, threshold: float) -> float:
        self._initial = float(threshold)
        self._current = float(threshold)
        return self._current

    @property
    def initial(self) -> float:
        if self._initial is None:
            raise RuntimeError(f"{self.name} policy used before calibrate()")
        return self._initial

    @property
    def current(self) -> float:
        return self._require()

    def _require(self) -> float:
        if self._current is None:
            raise RuntimeError(f"{self.name} policy used before calibrate()")
        return self._current

    # -- stream ---------------------------------------------------------
    def update(self, score: float) -> float:
        """Observe one score; return the threshold in force for it. Static by default."""
        return self._require()

    def predict(self, scores) -> tuple[np.ndarray, np.ndarray]:
        """Run the policy over a sequence: (predictions, threshold at each step).

        Safe to call on consecutive batches; a streaming policy carries state across them.
        """
        scores = np.asarray(scores, dtype=np.float64).ravel()
        trace = np.fromiter((self.update(s) for s in scores), dtype=np.float64, count=len(scores))
        return (scores >= trace).astype(np.int32), trace

    def finalize(self, scores, predictions) -> np.ndarray:
        """A last pass over the whole stream once it has been seen. Identity by default."""
        return np.asarray(predictions, dtype=np.int32)
