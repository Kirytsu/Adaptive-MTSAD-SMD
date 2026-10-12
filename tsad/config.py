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
    # Test windows overlap and each is scored on its last row (OmniAnomaly's protocol), so
    # every row from the `window`-th on has one score. `stride_test = window` tiles the
    # series instead, one score per timestep (M2N2's protocol).
    stride_test: int = 1
    stride_val: int = 1         # calibration windows at every timestep: an extreme-value fit needs a large batch
    scaler: Literal["standard", "minmax", "identity"] = "standard"
    # Chronological tail of the training file held out from model fitting. Threshold
    # policies calibrate on it, and LSTM-AE fits its Mahalanobis statistics there
    # (v_N1, Malhotra 2016 Section 3). 0.2 matches CANDI's TRAIN_RATIO = 0.8.
    val_fraction: float = 0.2


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 256       # CANDI's; M2N2's yaml default is 64 (`cfgs/train_defaults.yaml:7`)
    epochs: int = 30            # CANDI's; M2N2's yaml default is 10; the cap when early stopping is on
    # Early stopping on the calibration tail's reconstruction loss: stop after `patience`
    # epochs in a row that fail to improve the best loss by `min_delta`, and keep the best
    # epoch's weights. Both are TSB-AD's M2N2 values (`reference/CANDI/TSB-AD/TSB_AD/models/
    # M2N2.py:152`, `utils/torch_utility.py:9`). None runs every epoch and keeps the last one.
    # The references differ: M2N2 keeps the epoch with the lowest mean training loss
    # (`reference/M2N2/Exp/MLP.py:59-62`), CANDI the best validation epoch, checked every 5.
    patience: int | None = 5
    min_delta: float = 1e-4
    lr: float = 1e-3
    weight_decay: float = 0.0   # M2N2 sets L2_reg: 0
    seed: int = 2023            # the first of 2023/2024/2025
    # CANDI's pretraining recipe, off by default (the thesis grid trains with AdamW at a flat lr).
    # "adam" is `torch.optim.Adam`, whose weight decay is L2 added to the gradient, where AdamW
    # decouples it (`reference/CANDI/models/optimizer.py:17-22`).
    optimizer: Literal["adamw", "adam"] = "adamw"
    # "candi": per iteration, a linear warm-up from 1e-4 to `lr` over 5 epochs, then a cosine
    # to 0 at `epochs` (`reference/CANDI/utils/lr_policy.py`, `config.py:112-116`).
    lr_schedule: Literal["flat", "candi"] = "flat"
    # Check the tail's reconstruction MSE every `best_every` epochs and at the last epoch, keep
    # the best (strictly lower) checkpoint and never stop early: CANDI's rule
    # (`trainer.py:56-66,225-226`, `EVAL_PERIOD` 5). Takes the place of `patience`.
    best_every: int | None = None


@dataclass(frozen=True)
class TTAConfig:
    method: Literal["m2n2", "candi"] = "m2n2"
    # The one "TTA off" switch: whether the run path gets a per-method subdirectory and
    # the manager dispatches `update()`. False disables adaptation; `method` stays as is.
    enabled: bool = False
    # M2N2's stream batch: it adapts once per incoming batch of one. CANDI's is
    # `CandiConfig.batch_size`.
    batch_size: int = 1
    # M2N2's test-time learning rate. Test time uses plain SGD, which moves a weight by
    # lr x gradient, where training's Adam moves it by about lr, so SGD needs a larger value
    # than `TrainConfig.lr`. 0.01 is inside M2N2's cross-dataset range and equals CANDI's
    # own (`CandiConfig.lr`, a separate field: the two methods do not share one value).
    # M2N2's yaml default is 1e-3 (`cfgs/test_defaults.yaml:21`) and its SMD scripts use
    # 0.1 on 1-4 and 0.05 on 2-1. Provisional, with `gamma` and `CandiConfig`: decided
    # again once the last-row score exists.
    lr: float = 0.01
    # M2N2's test-time normalization. Switchable independently of `enabled`, because the
    # ablation that motivates it is the 2x2 of detrend against adaptation.
    # On for the thesis grid: M2N2 Table 3 shows adaptation is weaker without it (2-1: TTA alone
    # AUROC 0.689, detrend alone 0.749, both 0.764).
    # Only the cells that adapt feed it (S2, S4-gate); S3 streams a threshold over frozen
    # weights and scores the stream exactly as S1 does.
    detrend: bool = True
    gamma: float = 0.99         # M2N2 cfgs/test_defaults.yaml
    # "m2n2": M2N2's own online loop. "candi": M2N2's loss, gate and trend estimate as the
    # CANDI paper re-ran them inside its pipeline, for the reproduction only: SGD with momentum
    # 0.9, Nesterov and `CandiConfig.weight_decay` (`reference/CANDI/config.py:90-98`); a gate at
    # the alpha percentile of the validation window-mean scores, applied to per-timestep errors
    # (`threshold.py:32`, `tta/m2n2/adapter_m2n2.py:26-27`); and a batch scored before its
    # statistics enter the trend estimate (`predictor.py:78-84`).
    protocol: Literal["m2n2", "candi"] = "m2n2"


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
    # CANDI's stream batch (`reference/CANDI/config.py:70`, `_C.TEST.BATCH_SIZE`), where
    # M2N2's is `TTAConfig.batch_size`.
    batch_size: int = 256
    # lr, steps, gating_init: TSB-AD's tuned entry for CANDI (`reference/CANDI/TSB-AD/TSB_AD/HP_list.py:122`);
    # anomaly_ratio 5 is the paper's alpha. SGD, momentum 0.9, Nesterov (`reference/CANDI/config.py:91-95`).
    lr: float = 0.01
    weight_decay: float = 1e-4    # `reference/CANDI/config.py:91-96`; shipped `results/SMD_*/MLP/*/config.txt` agree
    min_samples: int = 16         # buffer before an update runs
    steps: int = 5                # optimizer steps per update
    gating_init: float = 0.5      # SANA's initial gate
    # Gradient-norm clip on the test-time update. The paper states 0.5; the released code declares
    # it (`reference/CANDI/config.py:97-98`) and never applies it. None keeps the thesis grid
    # unclipped; the reproduction preset sets the paper's value.
    grad_clip: float | None = None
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
    # Siffer et al. use d = 450, 10 and 50 in three separate runs; they give no default.
    dspot_depth: int = 10
    # NDT: historical window h and pruning percentage p (Hundman et al. arXiv:1802.04431).
    # The span fields below count scores in the stream NDT is fed, and these defaults are
    # telemanom's, in timesteps. At `stride_test` 1 that is one score per row for every
    # detector; with tiled windows a "window"-resolution detector (PCA, Isolation Forest)
    # gives one score per `stride_test` timesteps, which the values do not account for.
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
    # "m2n2": one score per timestep; "candi": one per window (see `MLPDetector`).
    score_protocol: Literal["m2n2", "candi"] = "m2n2"


@dataclass(frozen=True)
class LSTMAEParams(ModelParams):
    hidden: int = 128
    n_layers: int = 1
    dropout: float = 0.1


@dataclass(frozen=True)
class GRUAEParams(ModelParams):
    hidden: int = 128
    n_layers: int = 1
    dropout: float = 0.1


@dataclass(frozen=True)
class USADParams(ModelParams):
    latent_size: int = 40
    alpha: float = 0.1
    beta: float = 0.9


@dataclass(frozen=True)
class IsolationForestParams(ModelParams):
    # n_estimators, max_features: TSB-AD's tuned entry for IForest (`reference/CANDI/TSB-AD/TSB_AD/HP_list.py:97`,
    # scored with in `benchmark_exp/Run_Detector_M.py:12,51`). max_samples is the
    # original paper's default, 256 (the cap of sklearn's "auto").
    n_estimators: int = 25
    max_samples: int = 256
    max_features: float = 0.8


@dataclass(frozen=True)
class PCAParams(ModelParams):
    n_components: float = 0.25    # TSB-AD's `Optimal_Multi_algo_HP_dict` entry (`HP_list.py:99`)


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
    # A sub-folder of `runs/` this config's runs go under, so a run that must not share paths with
    # the thesis cells (the reproduction presets) has its own. Empty: `runs/<dataset>/<machine>/...`.
    run_group: str = ""
    models: dict = field(default_factory=dict)  # name -> ModelConfig
