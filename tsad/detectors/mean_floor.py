import time

import numpy as np

from tsad.config import MeanFloorParams, TrainConfig, TTAConfig
from tsad.detectors.base import BaseExecutor, ScoreResult


class MeanFloorExecutor(BaseExecutor):
    """Alves et al.'s no-training arithmetic-mean baseline (arXiv:2603.18985): "a
    no-training arithmetic-mean baseline stays within reach of both" OmniAnomaly and PCA
    (`upstream-reference-implementations.md`). Alves have no public code, so this is this
    project's own literal reading of "arithmetic-mean baseline": the per-feature training
    mean is the only statistic fit, and every point's score is its Euclidean distance from
    it — no windowing, one score per timestep, matching the reference's own unwindowed PCA
    protocol so both floors are read off the same per-timestep table.
    """

    score_resolution = "raw_native"

    def __init__(self, model_name: str, params: MeanFloorParams, train: TrainConfig,
                 tta: TTAConfig):
        super().__init__(model_name, params, train, tta)
        self.mean_vec = None

    def fit(self, x_train_raw: np.ndarray):
        t0 = time.perf_counter()
        self.mean_vec = np.asarray(x_train_raw).mean(axis=0)
        self.train_s = time.perf_counter() - t0

    def score(self, x_raw: np.ndarray, **kwargs) -> ScoreResult:
        distances = np.linalg.norm(np.asarray(x_raw) - self.mean_vec, axis=1)
        return ScoreResult(distances, None)

    def update(self, x_batch_raw: np.ndarray, mask: np.ndarray, optimizer=None):
        # Model-free floor: nothing to adapt.
        pass
