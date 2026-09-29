import numpy as np


def extract_features(windows: np.ndarray) -> np.ndarray:
    """
    Extract statistical and temporal window features.
    This project's own nine-statistic summary; neither M2N2 nor CANDI engineers
    features (both feed raw windows).
    """
    n_batch, w_size, n_feat = windows.shape
    
    # 1. Basic Stats (Batch, Features)
    mu = windows.mean(axis=1)
    sd = windows.std(axis=1)
    mx = windows.max(axis=1)
    mn = windows.min(axis=1)
    rg = mx - mn
    
    # 2. Temporal signature
    first = windows[:, 0, :]
    last = windows[:, -1, :]
    delta = last - first
    
    # Linear Slope (Least Squares)
    # x values are 0...w_size-1
    x = np.arange(w_size, dtype=np.float32)
    x_centered = x - x.mean()
    denom = np.sum(x_centered ** 2) + 1e-8
    
    # y centered (Batch, Window, Features)
    y_centered = windows - mu.reshape(n_batch, 1, n_feat)
    # (Batch, Features)
    slope = np.sum(y_centered * x_centered.reshape(1, w_size, 1), axis=1) / denom
    
    return np.concatenate([mu, sd, mx, mn, rg, first, last, delta, slope], axis=1).astype(np.float32)
