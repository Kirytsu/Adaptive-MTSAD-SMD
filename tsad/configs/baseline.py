"""
Baseline preset — the thesis grid: the config defaults plus the scenarios and models below.

Each value and its source is in `tsad/config.py`; the reproduction presets under
`experiments/repro/` copy each paper's own settings and never feed this grid.

Use:
    python run.py --preset baseline
    python run.py --preset baseline --scenario s1,s3 --machine 3-4
"""
from tsad.config import (
    ExperimentConfig, GRUAEParams, IsolationForestParams, LSTMAEParams, MLPParams, ModelConfig,
    PCAParams, USADParams,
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
    },
)
