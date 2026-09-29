"""M2N2: adapt on whatever the frozen threshold calls normal.

    tau    = init_thr                 # fixed for the whole stream
    ytilde = (A >= tau).float()       # A is (B, L): one score per timestep
    mask   = (ytilde == 0)            # learn from the timesteps below tau

`reference/M2N2/Exp/MLP.py:183-217`. The threshold never moves, which is exactly the
property S4-gate exists to question: on a stream that drifts upward, a frozen tau
eventually calls everything anomalous and adaptation stops.

The value of tau comes from the threshold policy, calibrated on the validation split. That
is a declared divergence from the reference, which sets tau from its `thresholding`
argument (`reference/M2N2/Exp/Tester.py:116-123`): a quantile of the training scores
(`q<level>`, swept per machine, e.g. q99.76 on 2-1) or `off_f1_best`, the best-F1 threshold
on the test labels. See the vault decision on threshold calibration.
"""
import numpy as np

from .base import TTAStrategy


class M2N2Strategy(TTAStrategy):
    def __init__(self, calibration_scores: np.ndarray, threshold: float, **kwargs):
        super().__init__(calibration_scores=calibration_scores, threshold=threshold, **kwargs)
        if threshold is None:
            raise ValueError("M2N2 gates on a frozen threshold; none was supplied.")
        self.threshold = float(threshold)

    def select(self, scores: np.ndarray):
        """Elementwise, so a `(B, L)` batch yields a `(B, L)` mask."""
        return np.asarray(scores) < self.threshold, self.threshold
