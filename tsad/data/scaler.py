import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

class ExperimentScaler:
    """Unified scaler supporting Standard, MinMax, and Identity variants."""

    def __init__(self, kind: str = "standard"):
        self.kind = kind.lower()
        if self.kind in ["minmax", "minmaxscaler"]:
            self.scaler = MinMaxScaler()
        elif self.kind in ["standard", "standardscaler"]:
            self.scaler = StandardScaler()
        else:
            self.scaler = None # Identity mode

    def fit_transform(self, train: np.ndarray) -> np.ndarray:
        if self.scaler is None:
            return train.astype(np.float32)
        return self.scaler.fit_transform(train).astype(np.float32)

    def transform(self, data: np.ndarray) -> np.ndarray:
        if self.scaler is None:
            return data.astype(np.float32)
        return self.scaler.transform(data).astype(np.float32)
