"""
Baseline preset — the thesis grid: the config defaults plus the scenarios and models below.

Values follow the vault decision `2026-09-23-thesis-protocol-parameters`; the reproduction
presets beside this one copy each paper's own settings and never feed this grid.

Use:
    python run.py --preset baseline
    python run.py --preset baseline --scenario s1,s3 --machine 3-4
"""
from tsad.config import (
    ExperimentConfig, GRUAEParams, IsolationForestParams, LSTMAEParams, MeanFloorParams,
    MLPParams, ModelConfig, PCAParams, USADParams,
)

# Every other value is the dataclass default in `tsad/config.py`, which is the thesis grid;
# each detector's own hyperparameters are the defaults of its params dataclass.
cfg = ExperimentConfig(
    scenarios=["s1", "s3"],
    models={
        # Comparison only (`--models mlp`/`--models ae_gru` turns them on): the thesis
        # adapts USAD and LSTM-AE.
        "mlp":              ModelConfig(enabled=False, params=MLPParams()),
        "ae_lstm":          ModelConfig(params=LSTMAEParams()),
        "ae_gru":           ModelConfig(enabled=False, params=GRUAEParams()),
        "usad":             ModelConfig(params=USADParams()),
        "isolation_forest": ModelConfig(params=IsolationForestParams()),
        "pca":              ModelConfig(params=PCAParams()),
        # Alves et al.'s model-free floors — S1 only (`upstream-reference-implementations.md`).
        "mean_floor":       ModelConfig(params=MeanFloorParams()),
        "pca_floor":        ModelConfig(params=PCAParams(n_components=0.5, windowless=True)),
    },
)
