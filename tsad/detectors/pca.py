import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from tsad.config import PCAParams, TrainConfig, TTAConfig
from tsad.detectors.base import Detector, ScoreResult, flatten_windows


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


class PCADetector(Detector):
    def __init__(self, model_name: str, params: PCAParams, train: TrainConfig, tta: TTAConfig):
        super().__init__(model_name, params, train, tta)
        self.n_components = params.n_components

    def fit(self, x_train_seq: np.ndarray, x_val: np.ndarray = None):
        """`x_val` is ignored: PCA has no epochs to stop."""
        self.build_detrender(x_train_seq.shape[-1])
        self.model_obj = PCAWrapper(n_components=self.n_components)
        self.model_obj.fit(flatten_windows(self._detrend(x_train_seq)))

    def score(self, x_seq: np.ndarray, **kwargs) -> ScoreResult:
        return ScoreResult(self.model_obj.score(flatten_windows(self._detrend(x_seq))), None)

    def update(self, x_batch_seq: np.ndarray, mask: np.ndarray, optimizer=None):
        pass
