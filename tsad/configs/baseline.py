"""
Baseline preset — the thesis grid's configuration.

Values follow the vault decision `2026-09-23-thesis-protocol-parameters`; the reproduction
presets beside this one copy each paper's own settings and never feed this grid.

Use:
    python run.py --preset baseline
    python run.py --preset baseline --scenario s1,s3 --machine 3-4
"""
from tsad.config import (
    CandiConfig,
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    PreprocessConfig,
    ThresholdConfig,
    TrainConfig,
    TTAConfig,
)

cfg = ExperimentConfig(
    data=DataConfig(
        dataset="SMD",
        machines=["3-4"],
    ),
    preprocess=PreprocessConfig(
        window=10,            # CANDI's SMD window; M2N2's 12 is a default never run on SMD
        stride_train=1,       # overlap gives the model more windows to fit
        stride_test=10,       # = window: test windows tile the series, one vote per timestep
        scaler="standard",
        val_fraction=0.2,        # CANDI TRAIN_RATIO = 0.8
    ),
    train=TrainConfig(
        batch_size=64,         # M2N2 protocol
        epochs=10,
        lr=1e-3,
        weight_decay=0.0,        # M2N2 sets L2_reg: 0
        seed=2023,             # the first of 2023/2024/2025
    ),
    tta=TTAConfig(
        method="m2n2",
        enabled=False,         # set True (or pick a method via CLI) to enable
        batch_size=1,          # M2N2 adapts once per incoming batch of one
        lr=1e-3,               # M2N2's untuned default (cfgs/test_defaults.yaml:21)
        history_len=100,       # predicted-normal scores kept by the strategy
        detrend=True,          # M2N2 Table 3: adaptation without it collapses
        gamma=0.99,            # M2N2 cfgs/test_defaults.yaml
    ),
    candi=CandiConfig(
        lr=0.01,               # CANDI's fixed, untuned setting (TSB-AD HP_list.py:122)
        steps=5,
        gating_init=0.5,
        anomaly_ratio=5.0,     # the paper presents the method at alpha = 5
    ),
    threshold=ThresholdConfig(
        static=["q99", "pot", "best_f1"],
        dynamic=["dspot", "ndt"],
        pot_init_quantile=0.98,
        dspot_depth=10,        # Siffer et al. evaluate d in {10, 50, 450}
        ndt_window=2100,       # Hundman et al. h
        ndt_pruning=0.13,      # Hundman et al. p
        ndt_smoothing_span=105,
        score_norm=None,
    ),
    scenarios=["s1", "s3"],
    models={
        # Comparison only (`--models mlp`/`--models ae_gru` turns them on): the thesis
        # adapts USAD and LSTM-AE.
        "mlp":              ModelConfig(enabled=False, params={"latent_dim": 128}),
        "ae_lstm":          ModelConfig(params={"hidden": 128, "n_layers": 3, "dropout": 0.1}),
        "ae_gru":           ModelConfig(enabled=False, params={"hidden": 128, "n_layers": 3, "dropout": 0.1}),
        "usad":             ModelConfig(params={"latent_size": 40, "alpha": 0.1, "beta": 0.9}),
        # n_estimators/max_features/n_components: TSB-AD's own tuned settings, not sklearn's
        # raw defaults — `Optimal_Multi_algo_HP_dict`, `reference/CANDI/TSB-AD/TSB_AD/
        # HP_list.py:97,99`, the values its own benchmark runner actually scores with
        # (`benchmark_exp/Run_Detector_M.py:12,51`).
        "isolation_forest": ModelConfig(params={"n_estimators": 25, "max_samples": 256, "max_features": 0.8}),
        "pca":              ModelConfig(params={"n_components": 0.25}),
        # Alves et al.'s model-free floors — S1 only (`upstream-reference-implementations.md`).
        "mean_floor":       ModelConfig(params={}),
        "pca_floor":        ModelConfig(params={"n_components": 0.5, "windowless": True}),
    },
)
