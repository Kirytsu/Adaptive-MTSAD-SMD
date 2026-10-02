"""
Pipeline configuration — single source of truth.

This module defines:

  1. **System constants** (DEVICE, PROJECT_ROOT, DATA_DIR, RUNS_DIR) — computed
     once at import time from the install path.
  2. **`ExperimentConfig`** dataclass tree — the typed, user-facing configuration.
     Presets under `tsad/configs/*.py` instantiate an `ExperimentConfig`
     and assign it to a module-level `cfg` variable; `run.py` imports the
     chosen preset and passes `cfg` into the pipeline.

The dataclass defaults are the thesis grid's values, so `configs/baseline.py` lists only
what deviates from them; the reproduction presets state everything they need themselves.

There is no JSON, no environment-variable bridge, no per-model `config.json`,
no runtime `params` dict. To change a value, edit a preset; to override at
run-time, use a CLI flag in `run.py` that applies `dataclasses.replace(...)`
to the loaded preset. A detector's own hyperparameters are one frozen dataclass per
detector (`MLPParams` and the others below), so a misspelled field is an error.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

import torch


# ---------------------------------------------------------------------------
# System constants — computed once at import time
# ---------------------------------------------------------------------------

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RUNS_DIR: Path = PROJECT_ROOT / "runs"
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# ExperimentConfig — typed dataclass tree
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DataConfig:
    dataset: Literal["SMD", "ASD"] = "SMD"
    machines: list = field(default_factory=lambda: ["3-4"])


@dataclass(frozen=True)
class PreprocessConfig:
    window: int = 10            # CANDI's SMD window; M2N2's 12 is a default never run on SMD
    stride_train: int = 1       # overlap gives the model more windows to fit
    stride_test: int = 10       # = window: test windows tile the series, one vote per timestep
    stride_val: int = 1         # calibration windows at every timestep: an extreme-value fit needs a large batch
    scaler: Literal["standard", "minmax", "identity"] = "standard"
    # Chronological tail of the training file held out from model fitting. Threshold
    # policies calibrate on it, and LSTM-AE fits its Mahalanobis statistics there
    # (v_N1, Malhotra 2016 Section 3). 0.2 matches CANDI's TRAIN_RATIO = 0.8.
    val_fraction: float = 0.2


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 64        # M2N2 protocol
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 0.0   # M2N2 sets L2_reg: 0
    seed: int = 2023            # the first of 2023/2024/2025


@dataclass(frozen=True)
class TTAConfig:
    method: Literal["m2n2", "candi"] = "m2n2"
    # The one "TTA off" switch: whether the run path gets a per-method subdirectory and
    # the manager dispatches `update()`. False disables adaptation; `method` stays as is.
    enabled: bool = False
    batch_size: int = 1         # M2N2 adapts once per incoming batch of one
    # M2N2's test-time learning rate, its untuned default (`cfgs/test_defaults.yaml:21`).
    # CANDI's is its own (`CandiConfig.lr`): the two methods' untuned settings differ, so
    # they cannot share one value.
    lr: float = 1e-3
    # Strategy history buffer length, in predicted-normal scores. Separate from the
    # threshold's calibration batch: the two were one value of 12 and meant different
    # things (see the vault decision on threshold policy).
    history_len: int = 100
    # M2N2's test-time normalization. Switchable independently of `enabled`, because the
    # ablation that motivates it is the 2x2 of detrend against adaptation.
    # On for the thesis grid: M2N2 Table 3 shows adaptation without it collapses.
    detrend: bool = True
    gamma: float = 0.99         # M2N2 cfgs/test_defaults.yaml


@dataclass(frozen=True)
class CandiConfig:
    """CANDI's curation parameters (`reference/CANDI/config.py:75-89`).

    Kept in their own section rather than inside `tta` because they configure one arm's
    method, the way `gamma` and `detrend` configure M2N2's.
    """
    use_fpm: bool = True          # false-positive mining; off = "everything below tau"
    use_sana: bool = True         # side-networks; off = adapt the detector itself
    use_hard: bool = True
    use_moderate: bool = True
    # The thesis grid uses CANDI's fixed, untuned setting (TSB-AD HP_list.py:122) and the
    # paper's alpha = 5; SGD, momentum 0.9, Nesterov (`config.py:92-95`).
    lr: float = 0.01
    min_samples: int = 16         # buffer before an update runs
    steps: int = 5                # optimizer steps per update
    gating_init: float = 0.5      # SANA's initial gate
    anomaly_ratio: float = 5.0    # percent of validation scores forming the hard set
    chi2_level: float = 0.05      # admission level for the Mahalanobis test


@dataclass(frozen=True)
class ThresholdConfig:
    """Threshold policies and the parameters that are theirs alone.

    `target_fpr` is declared once, here: every policy that has a risk level (the plain
    quantile, POT, DSPOT) derives it from this one number, so the whole pipeline aims at
    one false-positive rate. NDT has no such parameter — that exemption is a property of
    the method, not an omission. The calibration batch is not here either — it is the
    validation split.
    """
    static: list = field(default_factory=lambda: ["quantile", "pot", "best_f1"])
    dynamic: list = field(default_factory=lambda: ["dspot", "ndt"])
    # Fraction of normal (calibration) scores a threshold is willing to let through. The
    # "quantile" policy takes its row name from it (0.01 -> "q99", 0.005 -> "q99.5"); an
    # explicit "q99" entry must match it exactly (`thresholds/registry.py`'s own check).
    target_fpr: float = 0.01
    # POT/DSPOT: quantile of the initial threshold t, OmniAnomaly's `level` after its
    # `min_extrema` negation (`reference/OmniAnomaly/omni_anomaly/spot.py:186`).
    pot_init_quantile: float = 0.98
    # DSPOT drift depth d: the threshold is fitted on X_i - mean(last d values).
    # Siffer et al. evaluate d in {10, 50, 450}.
    dspot_depth: int = 10
    # NDT: historical window h and pruning percentage p (Hundman et al. arXiv:1802.04431).
    # The span fields below count scores in the stream NDT is fed, and these defaults are
    # telemanom's, in timesteps. That is one score per timestep for a "timestep"-resolution
    # detector (MLP, USAD, LSTM-AE, AE-GRU) but one per `stride_test` timesteps for a
    # "window"-resolution one (PCA, Isolation Forest), which the values do not yet account for.
    ndt_window: int = 2100
    ndt_pruning: float = 0.13
    # EWMA span for NDT's error smoothing: telemanom's
    # int(batch_size * window_size * smoothing_perc) = int(70 * 30 * 0.05).
    ndt_smoothing_span: int = 105
    # telemanom's own `config.yaml` defaults, ported this session
    # (`github.com/khundman/telemanom`, `telemanom/errors.py`): how often the threshold
    # is re-searched (every `ndt_batch_size` points, not every point), and how far a
    # flagged point's sequence is padded before pruning (`error_buffer`).
    ndt_batch_size: int = 70
    ndt_error_buffer: int = 100
    score_norm: Optional[Literal["zscore", "minmax"]] = None


@dataclass(frozen=True)
class ModelParams:
    """Base of every detector's own hyperparameters. The training settings (epochs, batch
    size, lr, weight decay, seed) are `TrainConfig`, shared by all detectors, and are not
    repeated in these. Each subclass's defaults are the thesis grid's values."""


@dataclass(frozen=True)
class MLPParams(ModelParams):
    latent_dim: int = 128
    # "m2n2": one score per timestep; "candi": one per window (see `MLPExecutor`).
    score_protocol: Literal["m2n2", "candi"] = "m2n2"


@dataclass(frozen=True)
class LSTMAEParams(ModelParams):
    hidden: int = 128
    n_layers: int = 3
    dropout: float = 0.1


@dataclass(frozen=True)
class GRUAEParams(ModelParams):
    hidden: int = 128
    n_layers: int = 3
    dropout: float = 0.1


@dataclass(frozen=True)
class USADParams(ModelParams):
    latent_size: int = 40
    alpha: float = 0.1
    beta: float = 0.9


@dataclass(frozen=True)
class IsolationForestParams(ModelParams):
    # TSB-AD's own tuned settings, not sklearn's raw defaults: `Optimal_Multi_algo_HP_dict`,
    # `reference/CANDI/TSB-AD/TSB_AD/HP_list.py:97,99`, the values its benchmark runner
    # actually scores with (`benchmark_exp/Run_Detector_M.py:12,51`).
    n_estimators: int = 25
    max_samples: int = 256
    max_features: float = 0.8


@dataclass(frozen=True)
class PCAParams(ModelParams):
    n_components: float = 0.25    # TSB-AD's tuned value (`HP_list.py:99`), as above
    # Alves et al.'s floor scores the unwindowed raw series (registry key "pca_floor").
    windowless: bool = False


@dataclass(frozen=True)
class MeanFloorParams(ModelParams):
    """Alves et al.'s arithmetic-mean floor fits one statistic and has nothing to tune."""


@dataclass(frozen=True)
class ModelConfig:
    """One detector's entry in `ExperimentConfig.models`. `params` must be the dataclass
    the detector's registry entry names; `build_detector` rejects any other."""
    params: ModelParams
    enabled: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    tta: TTAConfig = field(default_factory=TTAConfig)
    candi: CandiConfig = field(default_factory=CandiConfig)
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    scenarios: list = field(default_factory=lambda: ["s1"])
    models: dict = field(default_factory=dict)  # name -> ModelConfig

    def to_dict(self) -> dict:
        """Flat-ish dict for serialising the config alongside metrics.csv."""
        from dataclasses import asdict
        return asdict(self)
