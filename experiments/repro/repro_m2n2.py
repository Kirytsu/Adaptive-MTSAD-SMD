"""M2N2's own SMD settings, exactly as its scripts ran them — for the reproduction check
in the vault (`2026-09-23-reproduction-checks-verify-the-ports`), never for the thesis grid.

Only AUROC and AUPRC decide pass or fail there, and both are threshold-free, so every
variant below runs on this project's own quantile threshold rather than trying to
reproduce M2N2's per-run quantile sweep (`q97`...`q99.76`). F1 is still reported for
context, at the two threshold methods M2N2 itself reports per scenario: a quantile
(`q99.0`, this project's `"q99"`) and the oracle F1-best threshold on the test split
(`off_f1_best`, `reference/M2N2/Exp/Tester.py:121-122` — this project's `"best_f1"`).

Sources, all under `reference/M2N2/`:
    scripts/MLP/train/MLP.sh                     MLP training command, per machine
    scripts/MLP/test/SMD_machine-{1-4,2-1}.sh     MLP test-time settings, per machine
    scripts/baselines/{train,test}/USAD.sh        USAD training command (SMD rows)
    scripts/baselines/{train,test}/LSTMEncDec.sh  LSTM-AE training command (SMD rows)
    cfgs/train_defaults.yaml, cfgs/test_defaults.yaml    values no SMD script overrides

Usage: `from experiments.repro.repro_m2n2 import build; build("2-1", "mlp_online_detrend")`.
"""
import dataclasses

from tsad.config import (
    CandiConfig, DataConfig, ExperimentConfig, LSTMAEParams, MLPParams, ModelConfig,
    PreprocessConfig, ThresholdConfig, TrainConfig, TTAConfig, USADParams,
)

# Every SMD script, MLP or baseline: window_size=5 stride=5 eval_stride=5 batch_size=8.
WINDOW, STRIDE, BATCH = 5, 5, 8

# scripts/MLP/test/SMD_machine-*.sh: the online arm's test-time learning rate and detrend
# gamma are tuned per machine; everywhere else (window, batch, latent) is shared.
_MLP_TTA = {
    "1-4": {"ttlr": 0.1, "gamma": 0.4},
    "2-1": {"ttlr": 0.05, "gamma": 0.99},
}

# Table 1's paper numbers live in `scratch/repro/m2n2_paper_table.csv` (read by
# `paper_check.py`), the one home — not duplicated here.

# Table 3's 2x2 ablation on 2-1 (detrend x TTA), AUROC / AUPRC only (threshold-free), read
# from the paper itself (arXiv 2312.11976, Table 3; F1-PA is the column these were once
# shifted into: 0.814 / 0.855 / 0.881 / 0.974).
PAPER_TABLE3_2_1 = {
    (False, False): {"AUROC": 0.674, "AUPRC": 0.190},   # neither
    (True, False):  {"AUROC": 0.749, "AUPRC": 0.205},   # detrend alone
    (False, True):  {"AUROC": 0.689, "AUPRC": 0.204},   # TTA alone
    (True, True):   {"AUROC": 0.764, "AUPRC": 0.280},   # both (M2N2's full method)
}

# `scripts/baselines/train/USAD.sh` sets `epochs=30` on every SMD row; the MLP and LSTM-AE
# scripts set none, so those keep `train_defaults.yaml`'s 10.
USAD_EPOCHS = 30


def _base(machine: str, seed: int) -> ExperimentConfig:
    return ExperimentConfig(
        data=DataConfig(dataset="SMD", machines=[machine]),
        # M2N2 fits its scaler and trains on the FULL train split — no held-out validation
        # set at all (`reference/M2N2/data/load_data.py:419,439`: `TSADStandardDataset`
        # fits `transform` on the whole array when `flag=="train"`); its own threshold
        # calibrates off that same split's reconstruction scores
        # (`reference/M2N2/Exp/Tester.py:106-109`, `train_anoscs`). Our shared
        # `Preprocessor` always carves one off (CANDI's protocol,
        # `2026-09-23-thesis-protocol-parameters` — CANDI's FPM needs it), so this preset
        # shrinks it to the smallest functional size rather than special-casing the shared
        # module for one paper. AUROC/AUPRC don't depend on the calibration split at all,
        # only on how much data the model trained on — this is what closes that gap.
        preprocess=PreprocessConfig(window=WINDOW, stride_train=STRIDE, stride_test=STRIDE,
                                    scaler="standard", val_fraction=0.02),
        # patience=None: M2N2's own EarlyStopping (`reference/M2N2/utils/optim.py:17`) is
        # never called, so the reproduction runs its fixed 10 epochs.
        train=TrainConfig(batch_size=BATCH, epochs=10, lr=1e-3, weight_decay=0.0, seed=seed,
                          patience=None),
        # Off, and detrending off too: the config default turns it on for the thesis grid.
        tta=TTAConfig(method="m2n2", enabled=False, detrend=False),
        threshold=ThresholdConfig(static=["quantile", "best_f1"], dynamic=[]),
        scenarios=["s1"],
        models={
            "mlp":     ModelConfig(enabled=True, params=MLPParams(latent_dim=16, score_protocol="m2n2")),
            "ae_lstm": ModelConfig(enabled=False, params=LSTMAEParams(hidden=128, n_layers=3, dropout=0.1)),
            "usad":    ModelConfig(enabled=False, params=USADParams(latent_size=38, alpha=0.1, beta=0.9)),
        },
    )


def build(machine: str, variant: str, seed: int = 2021) -> ExperimentConfig:
    """
    machine  '1-4' or '2-1'
    variant  'mlp_offline'          MLP, no detrend, no adaptation (Table 1 "MLP" row)
             'mlp_offline_detrend'  MLP, detrend only, no adaptation (Table 3 DT column)
             'mlp_online'           MLP, adaptation only, no detrend (Table 3 TTA column)
             'mlp_online_detrend'   MLP, both — M2N2's full method (Table 1 "Ours" / Table 3)
             'usad_offline'         USAD, no adaptation (Table 1 "USAD" row)
             'lstm_offline'         LSTM-AE, no adaptation (Table 1 "LSTM" row)
    """
    cfg = _base(machine, seed)
    tta = _MLP_TTA[machine]

    if variant == "mlp_offline":
        return cfg
    if variant == "mlp_offline_detrend":
        return _with_tta(cfg, method="m2n2", enabled=False, detrend=True, gamma=tta["gamma"])
    if variant == "mlp_online":
        return _with_tta(cfg, method="m2n2", enabled=True, detrend=False, lr=tta["ttlr"],
                         scenarios=["s1", "s2"])
    if variant == "mlp_online_detrend":
        return _with_tta(cfg, method="m2n2", enabled=True, detrend=True, lr=tta["ttlr"],
                         gamma=tta["gamma"], scenarios=["s1", "s2"])
    if variant == "usad_offline":
        cfg = dataclasses.replace(cfg, train=dataclasses.replace(cfg.train, epochs=USAD_EPOCHS))
        return _only_model(cfg, "usad")
    if variant == "lstm_offline":
        return _only_model(cfg, "ae_lstm")
    raise ValueError(f"Unknown M2N2 reproduction variant {variant!r}")


def _with_tta(cfg, *, method, enabled, detrend, scenarios=("s1",), lr=1e-3, gamma=0.99):
    return dataclasses.replace(
        cfg,
        tta=TTAConfig(method=method, enabled=enabled, batch_size=1, lr=lr,
                     detrend=detrend, gamma=gamma),
        scenarios=list(scenarios),
    )


def _only_model(cfg, key: str):
    models = {name: dataclasses.replace(mc, enabled=(name == key)) for name, mc in cfg.models.items()}
    return dataclasses.replace(cfg, models=models)


# `run.py`'s preset loader wants a module-level `cfg`; the default is the offline MLP check
# on 2-1, since it needs no CLI machine/variant plumbing this project doesn't have yet.
cfg = build("2-1", "mlp_offline")
