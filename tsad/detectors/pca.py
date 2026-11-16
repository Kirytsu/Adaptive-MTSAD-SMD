import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from tsad.config import PCAParams, TrainConfig, TTAConfig
from tsad.detectors.base import Detector, ScoreResult, flatten_windows


class PCAWrapper:
    """PyOD/TSB-AD's PCA score, not sklearn reconstruction error: the sum of each sample's
    Euclidean distance to every kept principal component, each divided by that component's
    `explained_variance_ratio_` (`reference/CANDI/TSB-AD/TSB_AD/models/PCA.py:271-289`,
    `weighted=True`, `n_selected_components=None`, so every kept component is used).
    `cdist` measures the distance to the tip of each unit eigenvector, not to a hyperplane:
    the score is mostly the sample's distance from the mean. With `n_components=0.25` only
    the largest components are kept. It is a TSB-AD baseline, not Shyu et al. (2003)'s score."""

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
