import numpy as np
from sklearn.ensemble import IsolationForest
from tsad.config import IsolationForestParams, TrainConfig, TTAConfig
from tsad.detectors.base import Detector, ScoreResult, flatten_windows


class IFWrapper:
    def __init__(self, n_estimators=100, max_samples=256, max_features=1.0, random_state=42):
        self.model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            max_features=max_features,
            random_state=random_state,
            n_jobs=-1,
        )

    def fit(self, x):
        self.model.fit(x)

    def score(self, x):
        # Negate so higher = more anomalous (pipeline convention).
        return -self.model.score_samples(x)


class IFDetector(Detector):
    """TSB-AD's `IForest` also z-scores each window by default (`normalize=True`,
    `IForest.py:184-189`, `zscore(X, axis=1, ddof=1)` for multivariate input — a per-window
    renormalization, a different axis than this project's global per-feature
    `StandardScaler`). Skipped here for the same reason `pca.py` skips its own internal
    standardizer: re-normalising data the shared `Preprocessor` already scaled upstream
    would double-normalise it. Tried on 2026-11-11 with window 10 (S1, seed 2023): AUROC fell on
    all five machines checked (1-1 0.749 -> 0.415, 3-11 0.609 -> 0.311), so it stays off."""

    def __init__(self, model_name: str, params: IsolationForestParams,
                 train: TrainConfig, tta: TTAConfig):
        super().__init__(model_name, params, train, tta)

    def fit(self, x_train_seq: np.ndarray, x_val: np.ndarray = None):
        """`x_val` is ignored: a forest has no epochs to stop."""
        self.build_detrender(x_train_seq.shape[-1])
        self.model_obj = IFWrapper(
            n_estimators=self.params.n_estimators,
            max_samples=self.params.max_samples,
            max_features=self.params.max_features,
            # The configured seed, not a literal: with a fixed 42 every seed produced the
            # same forest and a three-seed run reported no variance at all.
            random_state=self.train.seed,
        )
        self.model_obj.fit(flatten_windows(self._detrend(x_train_seq)))

    def score(self, x_seq: np.ndarray, **kwargs) -> ScoreResult:
        return ScoreResult(self.model_obj.score(flatten_windows(self._detrend(x_seq))), None)

    def update(self, x_batch_seq: np.ndarray, mask: np.ndarray, optimizer=None):
        # Isolation Forest is a classical model; online backprop updates are not
        # supported. Retraining the forest each batch would dominate runtime.
        pass
