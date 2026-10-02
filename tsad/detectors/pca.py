import numpy as np
import time
import torch
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from tsad.config import DEVICE, PCAParams, TrainConfig, TTAConfig
from tsad.detectors.base import BaseExecutor, ScoreResult


def _flatten(x_seq: np.ndarray) -> np.ndarray:
    """(N, window, n_feat) -> (N, window * n_feat), the flattened raw window TSB-AD's
    `feature.py::Window.convert` produces. This project's shared `Preprocessor` already
    windowed and scaled the series upstream, so unlike the reference this skips its own
    internal `Window`/zscore/standardizer pass — re-normalising already-scaled data would
    double-normalise it."""
    return np.asarray(x_seq).reshape(len(x_seq), -1)


class PCAWrapper:
    """PyOD/TSB-AD's PCA score, not sklearn reconstruction error: the sum of each sample's
    weighted Euclidean distance to every fitted principal component, weighting components
    by `1 / explained_variance_ratio_` so the low-variance ones (where an outlier stands
    out most) dominate (`reference/CANDI/TSB-AD/TSB_AD/models/PCA.py:271-289`, `weighted=True`,
    `n_selected_components=None` — every component is selected, so the reference's
    `components_[-n_selected:]` slice is the full, order-independent set)."""

    def __init__(self, n_components=0.95):
        self.model = PCA(n_components=n_components)

    def fit(self, x):
        self.model.fit(x)
        self.weights = self.model.explained_variance_ratio_

    def score(self, x):
        return np.sum(cdist(x, self.model.components_) / self.weights, axis=1)


class PCAExecutor(BaseExecutor):
    def __init__(self, model_name: str, params: PCAParams, train: TrainConfig, tta: TTAConfig):
        super().__init__(model_name, params, train, tta)
        self.n_components = params.n_components
        # Alves et al.'s PCA floor is this same score, fed the unwindowed raw series
        # instead of windows — "PyOD PCA at cumulative explained variance tau = 0.5 with
        # no windowing at all" (`upstream-reference-implementations.md`). One registry
        # key ("pca") is windowed; a second ("pca_floor") sets this and reads the raw view.
        self.score_resolution = "raw_native" if params.windowless else "window"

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
        self.model_obj = PCAWrapper(n_components=self.n_components)
        self.model_obj.fit(_flatten(self._detrend(x_train_seq)))
        self.train_s = time.perf_counter() - t0

    def score(self, x_seq: np.ndarray, **kwargs) -> ScoreResult:
        return ScoreResult(self.model_obj.score(_flatten(self._detrend(x_seq))), None)

    def update(self, x_batch_seq: np.ndarray, mask: np.ndarray, optimizer=None):
        pass
