"""The CANDI paper's SMD reproduction (Kim et al., arXiv 2604.01845, AAAI 2026): Tables 1, 2 and 7
on SMD_1-7, 1-8, 2-1, 2-4 and 3-2, MLP backbone, window 10, stride 1, batch 256, alphas 0.5, 1
and 5. Never the thesis grid, which uses one setting for every machine.

AUROC and AUPRC decide pass or fail; F1 is reported beside the paper's value. Where the paper states
a setting the preset follows it (pretraining Adam at lr 1e-3, cosine schedule, 30 epochs, last 20%
of train as validation; test-time SGD Nesterov 0.9, weight decay 1e-4); where it is silent the
preset follows the code (L2 weight decay 1e-4 in pretraining, warm-up, best validation epoch).

Sources, all under `reference/CANDI/`:
    scripts/SMD_{1-7,1-8,2-1,2-4,3-2}/SMD_*_alpha_{0.5,1.0,5.0}.sh   per-machine, per-alpha
        test-time learning rate, steps and gating init (grid-searched against test labels,
        `TSB-AD/benchmark_exp/HP_Tuning_M.py:74`).
    config.py   window, batch, epochs and optimizer defaults no script overrides.
    threshold.py:32   F1 at `np.percentile(val_scores, 100 - alpha)`.

Usage: `from tsad.configs.repro_candi import build; build("2-1", 5.0)`.
"""
from tsad.config import (
    CandiConfig, DataConfig, ExperimentConfig, MLPParams, ModelConfig, PreprocessConfig,
    ThresholdConfig, TrainConfig, TTAConfig,
)

WINDOW, STRIDE, BATCH, LATENT = 10, 1, 256, 128
MACHINES = ("1-7", "1-8", "2-1", "2-4", "3-2")
ALPHAS = (0.5, 1.0, 5.0)
# The paper's appendix states gradient clipping at norm 0.5 for the test-time update; the released
# code declares it and never applies it (`reference/CANDI/config.py:97-98`). The paper wins here.
GRAD_CLIP = 0.5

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

# Table 1's alpha=5.0 column (Pretrained / M2N2 / CANDI) lives in
# `scratch/repro/candi_paper_table.csv` (read by `candi_check.py`), the one home — not
# duplicated here.

# FPM x SANA ablation, alpha=5.0 (Table 2): (use_fpm, use_sana) -> AUROC/AUPRC/F1.
PAPER_TABLE2_ALPHA5 = {
    "2-1": {
        (False, False): {"AUROC": 0.68, "AUPRC": 0.30, "F1": 0.31},   # M2N2
        (True, False):  {"AUROC": 0.71, "AUPRC": 0.34, "F1": 0.20},
        (False, True):  {"AUROC": 0.71, "AUPRC": 0.32, "F1": 0.33},
        (True, True):   {"AUROC": 0.78, "AUPRC": 0.35, "F1": 0.33},   # CANDI
    },
}


def _base(machine: str, seed: int, alpha: float) -> ExperimentConfig:
    return ExperimentConfig(
        # Own folder under `runs/`, one per alpha and seed, so a reproduction never shares paths
        # with the thesis cells (`runs/SMD/<machine>/mlp/...`).
        run_group=f"repro_candi/alpha{alpha:g}_seed{seed}",
        data=DataConfig(dataset="SMD", machines=[machine]),
        preprocess=PreprocessConfig(window=WINDOW, stride_train=STRIDE, stride_test=STRIDE,
                                    scaler="standard"),
        # The paper states Adam, lr 1e-3, a cosine schedule and 30 epochs; the code's own default lr
        # is 1e-4 (`reference/CANDI/config.py:105-116`), so the paper wins. Where the paper is
        # silent the code decides: L2 weight decay 1e-4 inside Adam (`models/optimizer.py:17-22`),
        # a 5-epoch warm-up from 1e-4, and the best validation epoch of those checked every 5
        # (`trainer.py:56-66`). The checkpoints CANDI ships were trained at 1e-4, so they are not
        # this recipe's target.
        train=TrainConfig(batch_size=BATCH, epochs=30, lr=1e-3, weight_decay=1e-4, seed=seed,
                          patience=None, optimizer="adam", lr_schedule="candi", best_every=5),
        # Detrending off: the config default turns it on for the thesis grid.
        tta=TTAConfig(method="candi", enabled=False, detrend=False),
        # F1 is taken at `np.percentile(val_scores, 100 - alpha)` (`reference/CANDI/threshold.py:32`);
        # the quantile policy reads `1 - target_fpr`.
        threshold=ThresholdConfig(static=["quantile"], dynamic=[], target_fpr=alpha / 100),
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
    cfg = _base(machine, seed, alpha)
    return dataclasses.replace(
        cfg,
        tta=TTAConfig(method="candi", enabled=True, lr=tuned["lr"], detrend=False),
        candi=CandiConfig(use_fpm=use_fpm, use_sana=use_sana, batch_size=BATCH, lr=tuned["lr"],
                          grad_clip=GRAD_CLIP,
                          steps=tuned["steps"], gating_init=tuned["gating_init"],
                          anomaly_ratio=alpha),
        scenarios=["s1", "s2"],
    )


def build_pretrained(machine: str, seed: int = 0, alpha: float = 5.0) -> ExperimentConfig:
    """S1 only, no adaptation — Table 1's "Pretrained" column at `alpha` (its AUROC and AUPRC do
    not depend on it; F1 does)."""
    return _base(machine, seed, alpha)


# The CANDI paper grid-searched M2N2's learning rate and gamma and does not name the winners
# (the repo ships no M2N2 script); these are the grid it states.
M2N2_LRS = (0.001, 0.003, 0.01, 0.03, 0.1)
M2N2_GAMMAS = (0.9, 0.99, 0.999, 0.9999)


def build_m2n2(machine: str, alpha: float, lr: float, gamma: float, seed: int = 0) -> ExperimentConfig:
    """Table 1's M2N2 column: M2N2's loss, gate and trend estimate run inside CANDI's pipeline
    (`TTAConfig(protocol="candi")`: momentum SGD, a gate at the alpha percentile of the validation
    window means, a batch scored before it is observed), 256 windows per step at stride 1, one
    step per batch (`reference/CANDI/tta/adapter.py`, `construct_adapter`)."""
    import dataclasses

    return dataclasses.replace(
        _base(machine, seed, alpha),
        run_group=f"repro_candi/m2n2_alpha{alpha:g}_seed{seed}_lr{lr:g}_gamma{gamma:g}",
        tta=TTAConfig(method="m2n2", enabled=True, protocol="candi", lr=lr, gamma=gamma,
                      detrend=True, batch_size=BATCH),
        candi=CandiConfig(batch_size=BATCH, grad_clip=GRAD_CLIP, anomaly_ratio=alpha),
        scenarios=["s1", "s2"],
    )


cfg = build("2-1", 5.0)
