import numpy as np
import time
import torch
from sklearn.ensemble import IsolationForest
from tsad.config import DEVICE, IsolationForestParams, TrainConfig, TTAConfig
from tsad.detectors.base import BaseExecutor, ScoreResult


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


def _flatten(x_seq: np.ndarray) -> np.ndarray:
    """(N, window, n_feat) -> (N, window * n_feat) — the flattened raw window TSB-AD's
    `feature.py::Window.convert` produces, without its internal re-windowing: this
    project's shared `Preprocessor` already windowed the series once upstream.

    TSB-AD's `IForest` also z-scores each window by default (`normalize=True`,
    `IForest.py:184-189`, `zscore(X, axis=1, ddof=1)` for multivariate input — a per-window
    renormalization, a different axis than this project's global per-feature
    `StandardScaler`). Skipped here for the same reason `pca.py` skips its own internal
    standardizer: re-normalising data the shared `Preprocessor` already scaled upstream
    would double-normalise it."""
    return np.asarray(x_seq).reshape(len(x_seq), -1)


class IFExecutor(BaseExecutor):
    def __init__(self, model_name: str, params: IsolationForestParams,
                 train: TrainConfig, tta: TTAConfig):
        super().__init__(model_name, params, train, tta)

    def _detrend(self, x_seq: np.ndarray) -> np.ndarray:
        """No-op unless `cfg.tta.detrend` attached a `Detrender` (`build_detrender`).
        Fit-time calls are always a no-op regardless — the mean is zero until `observe()`
        runs it during streaming (`experiments/cells/streaming.py`), same as every other detrended model."""
        if self.detrender is None:
            return x_seq
        x = torch.as_tensor(np.asarray(x_seq, dtype=np.float32)).to(DEVICE)
        return self.detrend(x).cpu().numpy()

    def fit(self, x_train_seq: np.ndarray):
        t0 = time.perf_counter()
        self.build_detrender(x_train_seq.shape[-1])
        self.model_obj = IFWrapper(
            n_estimators=self.params.n_estimators,
            max_samples=self.params.max_samples,
            max_features=self.params.max_features,
            # The configured seed, not a literal: with a fixed 42 every seed produced the
            # same forest and a three-seed run reported no variance at all.
            random_state=self.train.seed,
        )
        self.model_obj.fit(_flatten(self._detrend(x_train_seq)))
        self.train_s = time.perf_counter() - t0

    def score(self, x_seq: np.ndarray, **kwargs) -> ScoreResult:
        return ScoreResult(self.model_obj.score(_flatten(self._detrend(x_seq))), None)

    def update(self, x_batch_seq: np.ndarray, mask: np.ndarray, optimizer=None):
        # Isolation Forest is a classical model; online backprop updates are not
        # supported. Retraining the forest each batch would dominate runtime.
        pass
