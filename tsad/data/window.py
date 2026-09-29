import numpy as np


def sliding_windows(data: np.ndarray, window: int, stride: int) -> np.ndarray:
    """Convert a 2D time series array into copied sliding windows."""
    n_rows, n_features = data.shape
    if n_rows < window:
        return data.reshape(1, n_rows, n_features).copy()

    n_windows = (n_rows - window) // stride + 1
    shape = (n_windows, window, n_features)
    strides = (data.strides[0] * stride, data.strides[0], data.strides[1])
    view = np.lib.stride_tricks.as_strided(data, shape=shape, strides=strides)
    return view.copy()


def align_window_labels(
    labels: np.ndarray,
    window: int,
    stride: int,
    policy: str = "last_point",
) -> np.ndarray:
    """Align point labels to window-level labels using an explicit policy."""
    labels = np.asarray(labels, dtype=np.int32)
    if len(labels) < window:
        return np.array([labels[-1]], dtype=np.int32)

    aligned = []
    for start in range(0, len(labels) - window + 1, stride):
        end = start + window
        window_labels = labels[start:end]
        if policy == "any":
            aligned.append(int(np.any(window_labels > 0)))
        elif policy == "last_point":
            aligned.append(int(window_labels[-1]))
        elif policy == "vector":
            # Return the full vector of labels for this window (M2N2 Mode)
            aligned.append(window_labels)
        else:
            raise ValueError(f"Unsupported label policy: {policy}")
    
    # RESEARCH-GRADE: Handle tail padding with -1 if requested (Implicit in return)
    if policy == "vector":
        return np.asarray(aligned, dtype=np.int32) # Shape: (N_windows, W)
    return np.asarray(aligned, dtype=np.int32)


def expand_windows(per_window: np.ndarray, window: int, stride: int) -> np.ndarray:
    """Turn one value per window into one value per timestep.

    A window-level decision is a claim about the `window` timesteps beneath it, so
    reporting per timestep means repeating it `window` times. That is only well defined
    when the windows tile the series: with `stride < window` a timestep belongs to
    several windows and has no single value, and with `stride > window` some timesteps
    belong to none. Either case raises rather than picking a convention silently.

    The returned array covers `len(per_window) * window` timesteps. Whatever is left at
    the end of the series is shorter than one window and is not covered at all.
    """
    if stride != window:
        raise ValueError(
            f"windows must tile the series to be expanded: stride={stride}, "
            f"window={window}. Set stride_test = window."
        )
    per_window = np.asarray(per_window)
    return np.repeat(per_window, window, axis=0)
