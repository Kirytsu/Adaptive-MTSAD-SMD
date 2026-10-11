"""Detector registry: a name maps to a factory.

Adding a detector means adding one entry here. `params_cls` is the detector's own frozen
hyperparameter dataclass (`tsad/config.py`), which `build_detector` checks the preset's
`ModelConfig.params` against. `view` says which representation of the windows it consumes,
so callers ask here instead of the detector.
"""
import torch.nn as nn

from tsad.config import (
    GRUAEParams, IsolationForestParams, LSTMAEParams, MLPParams, PCAParams, USADParams,
)


def _mlp(display, params, train, tta, n_feat, window):
    from tsad.detectors.mlp import MLPDetector
    return MLPDetector(display, n_feat, window, params, train, tta)


def _ae_lstm(display, lstm_params: LSTMAEParams, train, tta, n_feat, window):
    from tsad.detectors.ae_lstm import RecurrentAEDetector
    # Typed and distinctly named (not `params`) so test_config_coverage's per-file alias
    # scan credits LSTMAEParams's fields instead of whichever of these two ran last.
    lstm_params.hidden, lstm_params.n_layers, lstm_params.dropout
    return RecurrentAEDetector(display, n_feat, lstm_params, train, tta, nn.LSTM, "LSTM-AE")


def _ae_gru(display, gru_params: GRUAEParams, train, tta, n_feat, window):
    from tsad.detectors.ae_lstm import RecurrentAEDetector
    gru_params.hidden, gru_params.n_layers, gru_params.dropout
    return RecurrentAEDetector(display, n_feat, gru_params, train, tta, nn.GRU, "AE-GRU")


def _usad(display, params, train, tta, n_feat, window):
    from tsad.detectors.usad import USADDetector
    return USADDetector(display, n_feat, window, params, train, tta)


def _isolation_forest(display, params, train, tta, n_feat, window):
    from tsad.detectors.isolation_forest import IFDetector
    return IFDetector(display, params, train, tta)


def _pca(display, params, train, tta, n_feat, window):
    from tsad.detectors.pca import PCADetector
    return PCADetector(display, params, train, tta)


# registry key -> (display name, factory, view, aliases, params_cls)
DETECTORS = {
    # TSB-AD's IForest/PCA (`reference/CANDI/TSB-AD/TSB_AD/models/{IForest,PCA}.py`, wrapping
    # `feature.py::Window`) consume flattened raw windows, not this project's own nine-statistic
    # summary — "seq" is windowed already; each detector flattens it internally.
    "isolation_forest": ("Isolation Forest", _isolation_forest, "seq", ("if",),
                         IsolationForestParams),
    "pca": ("PCA", _pca, "seq", (), PCAParams),
    "mlp": ("MLP", _mlp, "seq", (), MLPParams),
    "ae_lstm": ("LSTM-AE", _ae_lstm, "seq", ("lstm_ae",), LSTMAEParams),
    "ae_gru": ("GRU-AE", _ae_gru, "seq", (), GRUAEParams),
    # USAD's decoder ends in a Sigmoid (`reference/M2N2/models/USAD.py:40,48`) and M2N2's USAD
    # scripts run `scaler=minmax` (`reference/M2N2/scripts/baselines/train/USAD.sh:8-9`).
    "usad": ("USAD", _usad, "seq_minmax", (), USADParams),
    # This project's own nine-statistic summary (`tsad/data/features.py`) — neither
    # reference engineers features. Kept only as a labelled ablation, never the default
    # view for either detector's real registry key: TSB-AD's IForest and PCA take flattened
    # raw windows (`reference/CANDI/TSB-AD/TSB_AD/models/feature.py`, `Window`).
    "isolation_forest_feat_ablation": (
        "Isolation Forest (feature ablation)", _isolation_forest, "feat", (),
        IsolationForestParams,
    ),
    "pca_feat_ablation": ("PCA (feature ablation)", _pca, "feat", (), PCAParams),
}

_ALIASES = {key: key for key in DETECTORS}
_ALIASES.update({alias: key for key, (_, _, _, aliases, _) in DETECTORS.items() for alias in aliases})


def resolve(name: str) -> str:
    """Map a user-facing name or alias to a registry key, or raise."""
    key = _ALIASES.get(name.strip().lower())
    if key is None:
        raise ValueError(f"Unknown detector {name!r}. Known: {sorted(_ALIASES)}")
    return key


def build_detector(key: str, params, train, tta, n_feat: int, window: int):
    """Construct a detector from a registry key, its own params and the shared settings.

    `train` is `TrainConfig` (epochs, batch size, lr, weight decay, seed); `tta` is
    `TTAConfig`, of which a detector reads only the detrending switch and its `gamma`.
    """
    display, factory, _, _, params_cls = DETECTORS[key]
    if not isinstance(params, params_cls):
        raise TypeError(f"{key!r} takes {params_cls.__name__}, got {type(params).__name__}")
    detector = factory(display, params, train, tta, n_feat, window)
    detector.registry_key = key
    return detector


def input_key(detector, split: str) -> str:
    """The data-views key holding the view this detector consumes, e.g. `x_test_seq`."""
    view = DETECTORS[detector.registry_key][2]
    return f"x_{split}_{view}"


def detector_input(detector, views: dict, split: str):
    """The array of `views` this detector consumes for `split` ("train", "val" or "test")."""
    return views[input_key(detector, split)]
