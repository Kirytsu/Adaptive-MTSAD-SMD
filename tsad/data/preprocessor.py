import numpy as np

from tsad.config import PreprocessConfig
from .features import extract_features
from .scaler import ExperimentScaler
from .window import align_window_labels, expand_windows, sliding_windows


class Preprocessor:
    """
    M2N2-aligned Preprocessor.

    Protocol:
    - The training file is split chronologically into a fit portion and a held-out
      validation tail, following CANDI (`reference/CANDI/datasets/build.py:49-58`,
      `TRAIN_RATIO = 0.8`). Models fit on the first portion; threshold policies
      calibrate on the tail, which is windowed at every timestep so the calibration
      batch is large enough to fit a tail to.
    - Test windows tile the series (stride_test = window), so every reported number is
      per timestep and no timestep is counted twice. Training windows may overlap
      (stride_train is set separately).
    - Scaler is fit on the fit portion ONLY, then applied to validation and test —
      the same order CANDI uses (`build.py:71-73`).
    - Window labels use the 'any' policy: a window is anomalous if any timestep in it is.
      Evaluation is per timestep, on y_test_point.
    - y_test_raw (point-level labels) preserved for reference.
    """

    def __init__(self, pre: PreprocessConfig):
        self.pre = pre
        self.scaler = ExperimentScaler(kind=pre.scaler)
        self.feat_scaler = ExperimentScaler(kind=pre.scaler)
        # USAD's decoder ends in a Sigmoid and its own design assumes min-max input
        # regardless of what the rest of the run is scaled with — scaling is a method
        # knob for USAD, not a shared protocol constant
        # (`2026-09-21-usad-keeps-its-own-scaler`).
        self.minmax_scaler = ExperimentScaler(kind="minmax")

    def _impute(self, data: np.ndarray) -> np.ndarray:
        """Replace NaN/Inf with 0. Cast to float32."""
        return np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def process(self, raw_data: dict) -> dict:
        pre = self.pre
        window = pre.window
        stride = pre.stride_test
        stride_train = pre.stride_train
        stride_val = pre.stride_val

        train_raw = self._impute(raw_data["train"])
        test_raw = self._impute(raw_data["test"])
        labels_raw = np.asarray(raw_data["labels"], dtype=np.int32)

        n_feat = train_raw.shape[1]

        # 1. Chronological train/validation split, before scaling: the calibration tail
        #    must not shape the statistics the model is fit under.
        cut = int(len(train_raw) * (1.0 - pre.val_fraction))
        fit_raw, val_raw = train_raw[:cut], train_raw[cut:]
        if len(val_raw) < window:
            raise ValueError(
                f"val_fraction={pre.val_fraction} leaves {len(val_raw)} timesteps, "
                f"fewer than one window of {window}."
            )

        # 2. Scale (fit on the training portion only — M2N2/CANDI protocol)
        train_scaled = self.scaler.fit_transform(fit_raw)     # (T_fit, D)
        val_scaled = self.scaler.transform(val_raw)           # (T_val, D)
        test_scaled = self.scaler.transform(test_raw)         # (T_test, D)

        print(f"  [PRE] Scaler={self.scaler.kind} | train shape={train_scaled.shape} "
              f"| val shape={val_scaled.shape} | test shape={test_scaled.shape}")

        # 3. Window (separate stride for train vs test — M2N2 protocol)
        x_train_seq = sliding_windows(train_scaled, window, stride_train)  # (N_train, W, D)
        # Calibration windows default to every timestep (`stride_val` = 1), not the protocol stride:
        # they are never trained or evaluated on, and an extreme-value fit needs a
        # calibration batch of the order Siffer et al. use (n = 1000-2000). At stride 12 a
        # validation split of ~4700 timesteps yields 394 windows and 7 peaks above the 98th
        # percentile, too few for a GPD to be fitted at all.
        x_val_seq = sliding_windows(val_scaled, window, stride_val)         # (N_val, W, D)
        x_test_seq = sliding_windows(test_scaled, window, stride)          # (N_test, W, D)

        # 4. Labels at both levels. A window is anomalous when any timestep under it is,
        # which is what a per-window decision claims; the point labels are what results are
        # reported against, covering the span the windows tile and nothing else.
        y_test = align_window_labels(labels_raw, window, stride, policy="any")
        covered = len(x_test_seq) * window if stride == window else 0
        y_test_point = labels_raw[:covered]

        # Sanity checks
        assert len(x_test_seq) == len(y_test), (
            f"[BUG] x_test_seq windows={len(x_test_seq)} != y_test labels={len(y_test)}. "
            f"T_test={len(test_raw)}, W={window}, S={stride}"
        )
        if stride == window:
            uncovered = len(labels_raw) - covered
            assert 0 <= uncovered < window, (
                f"[BUG] windows do not tile the test series: covered {covered} of "
                f"{len(labels_raw)} timesteps with window={window}, stride={stride}"
            )
            if uncovered:
                print(f"  [PRE] Tail of {uncovered} timesteps is shorter than one window "
                      f"and is not evaluated.")
        else:
            print(f"  [PRE] stride_test={stride} != window={window}: windows overlap, so "
                  f"results cannot be reported per timestep.")

        n_anomaly_windows = int(np.sum(y_test == 1))
        print(
            f"  [PRE] Windows: train={len(x_train_seq)} val={len(x_val_seq)} "
            f"test={len(x_test_seq)} "
            f"| Test anomaly windows={n_anomaly_windows}/{len(y_test)} "
            f"({n_anomaly_windows/len(y_test):.1%})"
        )

        # 5. Features (for non-AE models like IsolationForest, PCA)
        x_train_feat = self.feat_scaler.fit_transform(extract_features(x_train_seq))
        x_val_feat = self.feat_scaler.transform(extract_features(x_val_seq))
        x_test_feat = self.feat_scaler.transform(extract_features(x_test_seq))

        # 6. USAD's own min-max view — fit on the same training portion, same windowing,
        # independent of whatever `preprocess.scaler` the rest of the run uses.
        train_minmax = self.minmax_scaler.fit_transform(fit_raw)
        val_minmax = self.minmax_scaler.transform(val_raw)
        test_minmax = self.minmax_scaler.transform(test_raw)
        x_train_seq_minmax = sliding_windows(train_minmax, window, stride_train)
        x_val_seq_minmax = sliding_windows(val_minmax, window, stride_val)
        x_test_seq_minmax = sliding_windows(test_minmax, window, stride)

        return {
            "x_train_seq": x_train_seq,    # (N_train, W, D)
            "x_val_seq": x_val_seq,        # (N_val, W, D)
            "x_test_seq": x_test_seq,      # (N_test, W, D)
            "x_train_feat": x_train_feat,  # (N_train, F)
            "x_val_feat": x_val_feat,      # (N_val, F)
            "x_test_feat": x_test_feat,    # (N_test, F)
            "x_train_seq_minmax": x_train_seq_minmax,  # (N_train, W, D) — USAD only
            "x_val_seq_minmax": x_val_seq_minmax,      # (N_val, W, D)
            "x_test_seq_minmax": x_test_seq_minmax,    # (N_test, W, D)
            # Unwindowed, per-timestep scaled series — Alves's model-free floors read
            # this directly (`upstream-reference-implementations.md`: PyOD PCA "at
            # cumulative explained variance tau = 0.5 with no windowing at all"). Same
            # rows as `y_test_raw`, so a floor never needs the window/stride tiling any
            # other view does.
            "x_train_raw": train_scaled,    # (T_fit, D)
            "x_val_raw": val_scaled,        # (T_val, D)
            "x_test_raw": test_scaled,      # (T_test, D)
            "y_test": y_test,              # (N_test,) window-level labels
            "y_test_point": y_test_point,  # (N_test * W,) labels of the tiled span
            "y_test_raw": labels_raw,      # (T_test,) raw point-level labels
            "meta": {
                "window": window,
                "stride": stride,
                "stride_train": stride_train,
                "val_fraction": pre.val_fraction,
                "n_feat": n_feat,
                "scaler": self.scaler.kind,
                "n_train_windows": len(x_train_seq),
                "n_val_windows": len(x_val_seq),
                "n_test_windows": len(x_test_seq),
            },
        }
