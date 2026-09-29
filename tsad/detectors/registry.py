"""Detector registry: a name maps to a factory.

Adding a detector means adding one entry here. `deep` says whether the detector takes
the training-level parameters (epochs, batch size, TTA learning rate) merged into its
config; classical detectors take only their own parameters. `view` says which
representation of the windows it consumes, so callers ask here instead of the detector.
"""


def _mlp(display, params, n_feat, window):
    from tsad.detectors.mlp import MLPExecutor
    return MLPExecutor(display, n_feat, window, params)


def _ae_lstm(display, params, n_feat, window):
    from tsad.detectors.ae_lstm import AEExecutor
    return AEExecutor(display, n_feat, params)


def _ae_gru(display, params, n_feat, window):
    from tsad.detectors.ae_gru import AEGRUExecutor
    return AEGRUExecutor(display, n_feat, params)


def _usad(display, params, n_feat, window):
    from tsad.detectors.usad import USADExecutor
    return USADExecutor(display, window * n_feat, params)


def _isolation_forest(display, params, n_feat, window):
    from tsad.detectors.isolation_forest import IFExecutor
    return IFExecutor(display, params)


def _pca(display, params, n_feat, window):
    from tsad.detectors.pca import PCAExecutor
    return PCAExecutor(display, params)


def _mean_floor(display, params, n_feat, window):
    from tsad.detectors.mean_floor import MeanFloorExecutor
    return MeanFloorExecutor(display, params)


# registry key -> (display name, factory, deep, view, aliases)
DETECTORS = {
    # TSB-AD's IForest/PCA (`reference/CANDI/TSB-AD/TSB_AD/models/{IForest,PCA}.py`, wrapping
    # `feature.py::Window`) consume flattened raw windows, not this project's own nine-statistic
    # summary — "seq" is windowed already; each detector flattens it internally.
    "isolation_forest": ("Isolation Forest", _isolation_forest, False, "seq", ("if",)),
    "pca": ("PCA", _pca, False, "seq", ()),
    "mlp": ("MLP", _mlp, True, "seq", ()),
    "ae_lstm": ("LSTM-AE", _ae_lstm, True, "seq", ("lstm_ae",)),
    "ae_gru": ("GRU-AE", _ae_gru, True, "seq", ()),
    # USAD's decoder ends in a Sigmoid; its own design assumes min-max input regardless of
    # what the rest of the run is scaled with (`2026-09-21-usad-keeps-its-own-scaler`).
    "usad": ("USAD", _usad, True, "seq_minmax", ()),
    # This project's own nine-statistic summary (`tsad/data/features.py`) — neither
    # reference engineers features. Kept only as a labelled ablation, never the default
    # view for either detector's real registry key (ticket 16).
    "isolation_forest_feat_ablation": (
        "Isolation Forest (feature ablation)", _isolation_forest, False, "feat", (),
    ),
    "pca_feat_ablation": ("PCA (feature ablation)", _pca, False, "feat", ()),
    # Alves et al.'s model-free floors: unwindowed, one score per timestep
    # (`upstream-reference-implementations.md`). S1-only — nothing here streams by
    # windows, which is what every S3/S4 cell iterates by (`ExperimentPipeline`'s
    # streaming filter skips any "raw_native" executor rather than misalign against it).
    "mean_floor": ("Arithmetic-Mean Floor", _mean_floor, False, "raw", ()),
    "pca_floor": ("PCA Floor (windowless)", _pca, False, "raw", ()),
}

_ALIASES = {key: key for key in DETECTORS}
_ALIASES.update({alias: key for key, (_, _, _, _, aliases) in DETECTORS.items() for alias in aliases})


def resolve(name: str) -> str:
    """Map a user-facing name or alias to a registry key, or raise."""
    key = _ALIASES.get(name.strip().lower())
    if key is None:
        raise ValueError(f"Unknown detector {name!r}. Known: {sorted(_ALIASES)}")
    return key


def is_deep(key: str) -> bool:
    return DETECTORS[key][2]


def build_detector(key: str, params: dict, n_feat: int, window: int):
    """Construct a detector from a registry key and its parameters."""
    display, factory, deep, _, _ = DETECTORS[key]
    if deep:
        # Weight initialisation happens in the factory and batch shuffling in `fit`, and
        # both draw from torch's global generator. Seeding here, once, before either,
        # makes the configured seed decide both (M2N2 seeds globally the same way,
        # `reference/M2N2/utils/tools.py:30`).
        import torch
        torch.manual_seed(int(params["seed"]))
    detector = factory(display, params, n_feat, window)
    detector.registry_key = key
    return detector


def input_key(detector, split: str) -> str:
    """The data_pack key holding the view this detector consumes, e.g. `x_test_seq`."""
    view = DETECTORS[detector.registry_key][3]
    return f"x_{split}_{view}"
