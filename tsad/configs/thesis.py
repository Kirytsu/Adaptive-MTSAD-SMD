"""Our setting: what the thesis runs, independent of which machines, models or seed a run picks (those are set in `run_all.py`).

  - pretraining is CANDI's recipe (Adam with L2 weight decay 1e-4, 5-epoch warm-up then cosine, 30 epochs, best validation
    epoch checked every 5);
  - one score per window, the mean of its position scores, against a window label (`score_protocol="window_mean"`, CANDI's
    unit), stride 1;
  - M2N2 runs on CANDI's implementation (`protocol="candi"`: batch 256, momentum SGD, the gradient clipped at 0.5) with this grid's own untuned lr 0.01 and
    gamma 0.99, and a detrender whose trend takes only the positions the gate passed; CANDI runs at lr 0.03 with the paper's gradient clip at 0.5 (`candi.grad_clip`), which its released code declares and never applies. Its side-networks start closed (`gating_init` 0), and the USAD and LSTM-AE
    runs skip false-positive mining (`fpm_off_for`: its chi-square cut-off was set for the MLP's encoder, and it admits
    almost nothing on LSTM-AE's latent and almost everything on USAD's). Nothing is tuned per machine;
  - S1 and S2 read the static thresholds q95, POT and the best-F1 oracle; S3 and S4 the streaming ones, DSPOT and
    `dspot_recal` (DSPOT with a memory-driven recalibration, `tsad/thresholds/dspot.py`; it replaced NDT on 2026-10-30);
  - S2 adapts once per static threshold, that row's own S1 threshold being the update gate (`s2_gate_per_threshold`; for
    CANDI it replaces the curation's own score threshold, the way the streaming threshold's call does in S4);
  - S4 gates the update with the streaming threshold itself: the one DSPOT at risk 0.01 gates and predicts (`gate_risk` unset), and
    `dspot_recal` for `dspot_recal`. DSPOT and POT start at the initial level 0.95.
The other two presets copy a paper's own setting: `m2n2` (M2N2's online loop) and `candi` (the CANDI paper's SMD tables).
"""
from tsad.config import (
    CandiConfig, DataConfig, ExperimentConfig, IsolationForestParams, LSTMAEParams, MLPParams, ModelConfig, PCAParams,
    ThresholdConfig, TrainConfig, TTAConfig, USADParams,
)

cfg = ExperimentConfig(
    run_group="thesis",
    data=DataConfig(dataset="SMD", machines=["1-7", "1-8", "2-1", "2-4", "3-2"]),
    train=TrainConfig(epochs=30, lr=1e-3, weight_decay=1e-4, seed=2023, patience=None,
                      optimizer="adam", lr_schedule="candi", best_every=5),
    tta=TTAConfig(method="m2n2", enabled=True, protocol="candi", batch_size=256, detrend=True, detrend_gated=True,
             clip_scale="level"),
    candi=CandiConfig(lr=0.03, gating_init=0.0, fpm_off_for=["USAD", "LSTM-AE"], moderate_rule="or"),
    threshold=ThresholdConfig(static=["q95", "pot", "best_f1"], dynamic=["dspot", "dspot_recal"], pot_init_quantile=0.95,
                              s4_on_s2_scores=False, s2_gate_per_threshold=True),
    scenarios=["s1", "s2", "s3", "s4_gate"],
    score_protocol="window_mean",
    models={
        "mlp": ModelConfig(params=MLPParams()),
        "usad": ModelConfig(params=USADParams()),
        "ae_lstm": ModelConfig(params=LSTMAEParams()),
        "isolation_forest": ModelConfig(params=IsolationForestParams()),
        "pca": ModelConfig(params=PCAParams()),
    },
)
