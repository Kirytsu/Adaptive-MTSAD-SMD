"""
M2N2's setting: the config defaults, which run M2N2's own online loop (`tta.protocol="m2n2"`, a stream batch of one, plain
SGD) and score each position, with the scenarios and models below.

Each value and its source is in `tsad/config.py`. The other presets are `candi` (the CANDI paper's SMD setting) and `thesis`.

Use:
    python run.py --preset m2n2
    python run.py --preset m2n2 --scenario s1,s3 --machine 3-4
"""
from tsad.config import (
    ExperimentConfig, GRUAEParams, IsolationForestParams, LSTMAEParams, MLPParams, ModelConfig,
    PCAParams, USADParams,
)

# Every other value is the dataclass default in `tsad/config.py`, which is the main grid;
# each detector's own hyperparameters are the defaults of its params dataclass.
cfg = ExperimentConfig(
    scenarios=["s1", "s3"],
    models={
        # Comparison only (`--models mlp`/`--models ae_gru` turns them on): the main grid
        # adapts USAD and LSTM-AE.
        "mlp":              ModelConfig(enabled=False, params=MLPParams()),
        "ae_lstm":          ModelConfig(params=LSTMAEParams()),
        "ae_gru":           ModelConfig(enabled=False, params=GRUAEParams()),
        "usad":             ModelConfig(params=USADParams()),
        "isolation_forest": ModelConfig(params=IsolationForestParams()),
        "pca":              ModelConfig(params=PCAParams()),
    },
)
