"""
Baseline preset — the thesis grid: the config defaults plus the scenarios and models below.

Values follow the vault decision `2026-09-23-thesis-protocol-parameters`; the reproduction
presets beside this one copy each paper's own settings and never feed this grid.

Use:
    python run.py --preset baseline
    python run.py --preset baseline --scenario s1,s3 --machine 3-4
"""
from tsad.config import ExperimentConfig, ModelConfig

# Every other value is the dataclass default in `tsad/config.py`, which is the thesis grid.
cfg = ExperimentConfig(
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
