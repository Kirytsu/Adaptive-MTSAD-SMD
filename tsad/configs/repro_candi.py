"""CANDI's own settings, exactly as its per-machine, per-alpha scripts ran them — for the
reproduction check in the vault (`2026-09-23-reproduction-checks-verify-the-ports`), never
for the thesis grid, which uses one untuned setting instead
(`2026-09-23-thesis-protocol-parameters`).

Only AUROC and AUPRC decide pass or fail; F1 is reported for context. Pretraining uses the
paper's Adam lr (1e-3), not the code's 1e-4 default — paper over code
(`2026-09-23-the-paper-is-the-truth-over-the-implementation`).

Sources, all under `reference/CANDI/`:
    scripts/SMD_{1-7,1-8,2-1,2-4,3-2}/SMD_*_alpha_{0.5,1.0,5.0}.sh   per-machine, per-alpha
        TTA learning rate, steps and gating (grid-searched against test labels,
        `TSB-AD/benchmark_exp/HP_Tuning_M.py:74` — reproduced here for verification only,
        never inherited by the thesis grid).
    config.py   shared window, batch, epoch and optimizer defaults no script overrides.

Usage: `from tsad.configs.repro_candi import build; build("2-1", 5.0)`.
"""
from tsad.config import (
    CandiConfig, DataConfig, ExperimentConfig, MLPParams, ModelConfig, PreprocessConfig,
    ThresholdConfig, TrainConfig, TTAConfig,
)

WINDOW, STRIDE, BATCH, LATENT = 10, 1, 256, 128
MACHINES = ("1-7", "1-8", "2-1", "2-4", "3-2")
ALPHAS = (0.5, 1.0, 5.0)

# scripts/SMD_<machine>/SMD_<machine>_alpha_<alpha>.sh: (lr, steps, gating_init) per pair.
_TUNED = {
    ("1-7", 0.5): {"lr": 0.001, "steps": 1, "gating_init": 0.5},
    ("1-7", 1.0): {"lr": 0.001, "steps": 1, "gating_init": 0.5},
    ("1-7", 5.0): {"lr": 0.001, "steps": 1, "gating_init": 0.5},
    ("1-8", 0.5): {"lr": 0.1,   "steps": 1, "gating_init": 0.5},
    ("1-8", 1.0): {"lr": 0.1,   "steps": 1, "gating_init": 0.5},
    ("1-8", 5.0): {"lr": 0.03,  "steps": 1, "gating_init": 0.5},
    ("2-1", 0.5): {"lr": 0.01,  "steps": 5, "gating_init": 0.5},
    ("2-1", 1.0): {"lr": 0.03,  "steps": 5, "gating_init": 0.5},
    ("2-1", 5.0): {"lr": 0.1,   "steps": 5, "gating_init": 0.5},
    ("2-4", 0.5): {"lr": 0.01,  "steps": 5, "gating_init": 0.5},
    ("2-4", 1.0): {"lr": 0.01,  "steps": 5, "gating_init": 0.5},
    ("2-4", 5.0): {"lr": 0.1,   "steps": 5, "gating_init": 0.0},
    ("3-2", 0.5): {"lr": 0.03,  "steps": 1, "gating_init": 0.1},
    ("3-2", 1.0): {"lr": 0.03,  "steps": 1, "gating_init": 0.1},
    ("3-2", 5.0): {"lr": 0.03,  "steps": 1, "gating_init": 0.0},
}

# Table 1, alpha=5.0 column (AUROC/AUPRC/F1), Pretrained / M2N2 / CANDI. Comparison data,
# not configuration — never read by the pipeline.
PAPER_TABLE1_ALPHA5 = {
    "1-7": {"pretrained": {"AUROC": 0.883, "AUPRC": 0.703, "F1": 0.724},
            "m2n2":       {"AUROC": 0.886, "AUPRC": 0.718, "F1": 0.723},
            "candi":      {"AUROC": 0.922, "AUPRC": 0.737, "F1": 0.725}},
    "1-8": {"pretrained": {"AUROC": 0.719, "AUPRC": 0.332, "F1": 0.092},
            "m2n2":       {"AUROC": 0.772, "AUPRC": 0.354, "F1": 0.115},
            "candi":      {"AUROC": 0.867, "AUPRC": 0.423, "F1": 0.213}},
    "2-1": {"pretrained": {"AUROC": 0.648, "AUPRC": 0.275, "F1": 0.273},
            "m2n2":       {"AUROC": 0.683, "AUPRC": 0.296, "F1": 0.309},
            "candi":      {"AUROC": 0.780, "AUPRC": 0.348, "F1": 0.327}},
    "2-4": {"pretrained": {"AUROC": 0.821, "AUPRC": 0.457, "F1": 0.316},
            "m2n2":       {"AUROC": 0.828, "AUPRC": 0.461, "F1": 0.311},
            "candi":      {"AUROC": 0.899, "AUPRC": 0.600, "F1": 0.512}},
    "3-2": {"pretrained": {"AUROC": 0.451, "AUPRC": 0.159, "F1": 0.247},
            "m2n2":       {"AUROC": 0.640, "AUPRC": 0.188, "F1": 0.194},
            "candi":      {"AUROC": 0.717, "AUPRC": 0.199, "F1": 0.262}},
}

# FPM x SANA ablation, alpha=5.0 (Table 2): (use_fpm, use_sana) -> AUROC/AUPRC/F1.
PAPER_TABLE2_ALPHA5 = {
    "2-1": {
        (False, False): {"AUROC": 0.68, "AUPRC": 0.30, "F1": 0.31},   # M2N2
        (True, False):  {"AUROC": 0.71, "AUPRC": 0.34, "F1": 0.20},
        (False, True):  {"AUROC": 0.71, "AUPRC": 0.32, "F1": 0.33},
        (True, True):   {"AUROC": 0.78, "AUPRC": 0.35, "F1": 0.33},   # CANDI
    },
}


def _base(machine: str, seed: int) -> ExperimentConfig:
    return ExperimentConfig(
        data=DataConfig(dataset="SMD", machines=[machine]),
        preprocess=PreprocessConfig(window=WINDOW, stride_train=STRIDE, stride_test=STRIDE,
                                    scaler="standard"),
        # Paper over code: Adam lr 1e-3 with cosine scheduling, 30 epochs
        # (`reference/CANDI/config.py:105-107,115`; the code's own default there is 1e-4).
        train=TrainConfig(batch_size=BATCH, epochs=30, lr=1e-3, weight_decay=0.0, seed=seed),
        # Detrending off: the config default turns it on for the thesis grid.
        tta=TTAConfig(method="candi", enabled=False, detrend=False),
        threshold=ThresholdConfig(static=["quantile"], dynamic=[]),
        scenarios=["s1"],
        # `score_protocol="candi"`: one score per window (`reference/CANDI/models/mlp/
        # modeling_mlp.py:46`), evaluated at CANDI's own stride=1 rather than expanded to
        # points — the thesis grid's MLP entry stays on the default M2N2 protocol.
        models={"mlp": ModelConfig(enabled=True,
                                    params=MLPParams(latent_dim=LATENT, score_protocol="candi"))},
    )


def build(machine: str, alpha: float, seed: int = 0, use_fpm: bool = True,
          use_sana: bool = True) -> ExperimentConfig:
    """The pretrained (`enabled=False`, S1 only) and the M2N2/CANDI arms all start from the
    same `_base`; pass `enabled=True` implicitly by requesting a scenario with S2."""
    import dataclasses

    tuned = _TUNED[(machine, alpha)]
    cfg = _base(machine, seed)
    return dataclasses.replace(
        cfg,
        tta=TTAConfig(method="candi", enabled=True, batch_size=BATCH, lr=tuned["lr"],
                     history_len=100, detrend=False),
        candi=CandiConfig(use_fpm=use_fpm, use_sana=use_sana, lr=tuned["lr"],
                          steps=tuned["steps"], gating_init=tuned["gating_init"],
                          anomaly_ratio=alpha),
        scenarios=["s1", "s2"],
    )


def build_pretrained(machine: str, seed: int = 0) -> ExperimentConfig:
    """S1 only, no adaptation — Table 1's "Pretrained" column."""
    return _base(machine, seed)


cfg = build("2-1", 5.0)
