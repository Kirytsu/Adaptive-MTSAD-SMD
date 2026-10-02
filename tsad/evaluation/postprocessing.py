import numpy as np

# 1e6: this project's cap for an infinite score (no reference value)
SCORE_CAP = 1e6


def cap_scores(scores: np.ndarray) -> np.ndarray:
    """The one place a NaN or an infinite score becomes a finite one: NaN and -inf to 0,
    +inf to `SCORE_CAP`. Applied where a detector's scores enter the pipeline (the
    runner's offline scoring, the streaming loop and the TTA gate), so the threshold, the
    adaptation gate and the reported scores all see the same numbers."""
    return np.nan_to_num(np.asarray(scores), nan=0.0, posinf=SCORE_CAP, neginf=0.0)


class ScoreProcessor:
    """
    Minimal score post-processor for direction check and optional normalization.

    M2N2 Alignment:
    - No score normalization by default (`cfg.threshold.score_norm` is None).
    - Direction: anomaly scores MUST be higher for anomalies. The detector declares
      which end is anomalous; nothing is inferred from the data.
    """

    def __init__(self, norm_type: str = None):
        self.norm_type = norm_type
        self.mu = 0.0
        self.std = 1.0

    def orient(self, train: np.ndarray, test: np.ndarray, direction: str):
        """Put scores on the convention `higher = more anomalous`.

        The detector declares its direction (see `BaseExecutor.score_direction`). Earlier
        versions inferred it by comparing quantiles of the two splits, which could invert a
        detector's polarity on a heavy-tailed training distribution. The scores arrive
        already capped (`cap_scores`).
        """
        if direction == "lower_is_worse":
            return -train, -test
        if direction != "higher_is_worse":
            raise ValueError(f"Unknown score direction: {direction!r}")
        return train, test

    def normalize(self, train_scores: np.ndarray, test_scores: np.ndarray):
        """Optionally normalize scores using training statistics."""
        self.mu = float(np.mean(train_scores))
        self.std = float(np.std(train_scores))

        if self.norm_type == "zscore":
            std = max(self.std, 1e-6)
            return (train_scores - self.mu) / std, (test_scores - self.mu) / std

        if self.norm_type == "minmax":
            s_min, s_max = np.min(train_scores), np.max(train_scores)
            denom = max(s_max - s_min, 1e-6)
            return (train_scores - s_min) / denom, (test_scores - s_min) / denom

        # No normalization — return as-is (M2N2 default)
        return train_scores, test_scores

    def process(self, train_scores: np.ndarray, test_scores: np.ndarray,
                direction: str = "higher_is_worse"):
        train, test = self.orient(train_scores, test_scores, direction)
        return self.normalize(train, test)

    def smooth_predictions(self, predictions: np.ndarray) -> np.ndarray:
        """No-op for M2N2 alignment (no post-hoc smoothing)."""
        return predictions
