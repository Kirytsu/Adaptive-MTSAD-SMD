# Dynamic Thresholding with Test-Time Adaptation for Server Anomaly Detection

Research pipeline for multivariate time-series anomaly detection on the Server Machine
Dataset (SMD). The question it measures is whether **streaming thresholds and test-time
adaptation help each other**, or whether either alone accounts for the gain.

> **Status.** Parameters, detector roster, threshold family and the four-cell design
> described below are wired in code, not just decided — `tsad/config.py` holds the values
> currently running and `tsad/configs/baseline.py` only the scenarios and models (the baseline preset runs
> S1 and S3; adaptation is off until `tta.enabled` is turned on). Claims about the papers
> cite either a file under `reference/` or a paper identifier; the provenance of each
> parameter value, and which ones are weakly sourced, is in the vault notes named at the
> end of the parameters section.

---

## Why this question

Two things motivate the design, both from published results rather than intuition.

**The threshold moves the score more than the model does.** Alves et al. (arXiv:2603.18985)
compare OmniAnomaly against a plain PCA baseline on all 28 SMD machines over 100 runs under
identical thresholding. PCA matches OmniAnomaly and beats it without point adjustment, and
a no-training arithmetic-mean baseline stays within reach of both. Meanwhile the same
scores under a grid-searched threshold reach F1 0.930 and under POT only 0.594. Model
choice moved F1 by about 0.01; threshold choice moved it by 0.34.

**Neither adaptation paper adapts its threshold.** M2N2 (arXiv:2312.11976) freezes `tau`
for the whole stream. CANDI (arXiv:2604.01845) sets its threshold once from validation
scores. So the streaming-threshold axis is unclaimed, and it is the axis carrying the
variance.

**Adaptation without trend handling is weaker, and can fail.** M2N2's own ablation (their
Table 3) reports that model updates *without* the detrending module collapse on MSL (F1 0.019
against 0.440 with both components); on SMD 2-1 the AUROC is 0.689 for adaptation alone, 0.749
for detrending alone and 0.764 for both. Any TTA arm here must carry both halves.

---

## Experimental design

Four cells. The threshold axis and the adaptation axis cross. S4 gates its update on the
streaming threshold itself, because the coupling cannot be tested with a frozen gate.

| Cell | Threshold | Adaptation | What gates the update |
|---|---|---|---|
| S1 | static | off | — |
| S2 | static | on | frozen `tau` |
| S3 | streaming | off | — |
| S4-gate | streaming | on | the streaming threshold |

S4-gate is the coupling condition: when a stream drifts upward, a frozen gate is exceeded
by nearly every window, the update mask empties and adaptation stops when it is most
needed. The gap between S4-gate and S2 (frozen gate, static threshold) and S3 (streaming
threshold, no adaptation) is the headline measurement.

The gate described above is M2N2's. CANDI selects whole windows by its own rule: a latent
distance test plus a score test against its own threshold (the (100 − α)th percentile of
validation scores). In S2 that threshold stays CANDI's own; in S4-gate the
streaming threshold's decision replaces the score test, so S4-gate differs from S2 for
CANDI as well (`tsad/adaptation/candi.py`, `CANDIStrategy.curate`).

### Thresholds

Four reported policies, forming a 2×2 of static/streaming × parametric/non-parametric,
plus an oracle ceiling that is never compared as a peer.

| | Non-parametric | Extreme-value |
|---|---|---|
| **Static** | P99 of validation scores | POT |
| **Streaming** | NDT | DSPOT |
| **Ceiling** | best-F1 oracle: the threshold with the best raw F1 on the test scores (CANDI's `best_f1`; uses test labels) | |

- **P99** — supported upstream as `th_q99` (`reference/M2N2/Exp/Tester.py:107`).
- **POT** — as OmniAnomaly implements it (`reference/OmniAnomaly/omni_anomaly/eval_methods.py:120`):
  `SPOT(q)` run with `dynamic=False`, threshold reported as `-mean(thresholds)`, scores
  negated via `min_extrema=True`. OmniAnomaly itself tunes its initial level per SMD
  group — 0.0050, 0.0075, 0.0001 for groups 1, 2, 3 — with risk `q = 1e-3`. **Declared
  divergence:** this project uses one shared `pot_init_quantile = 0.98` (the 0.98 quantile
  is the same calibration point once its `min_extrema` negation is accounted for,
  `tsad/thresholds/static.py`'s `PotPolicy`) and one shared `target_fpr = 0.01` (`ThresholdConfig.target_fpr`) for every
  machine, not a per-group tuned level — the same reasoning as the TTA learning rate
  below: a per-machine-group tuned knob inside the arm being measured would confound it.
- **DSPOT** — Siffer et al., KDD 2017. Three parameters, `DSPOT(X, n, d, q)`: calibration
  batch `n`, drift depth `d` where SPOT runs on `X_i − mean(last d values)`, risk `q`. The
  paper runs n = 1000–2000 and d ∈ {10, 50, 450}, and states that n is not a sensitive
  parameter.
- **NDT** — Hundman et al., arXiv:1802.04431. EWMA-smoothed errors over `h = 2100`;
  `ε = μ(e_s) + z·σ(e_s)` with `z ∈ {2.5 … 10.0}` (telemanom's code searches 2.5 … 11.5 and falls back to 12; ours follows the code) chosen by
  `argmax [Δμ/μ + Δσ/σ] / (|e_a| + |E_seq|²)`; pruning at `p = 0.13`. Pruning is not
  optional — without it their precision falls from 87.5% to 48.9%.

A single `target_fpr = 0.01` (`ThresholdConfig.target_fpr`) derives the percentile and risk levels of P99, POT and DSPOT.
NDT has no false-alarm parameter and is exempt by construction.

### Detectors

| Role | Model | Input | Source |
|---|---|---|---|
| Classical | PCA, 0.25 components | flattened window | `reference/CANDI/TSB-AD/TSB_AD/models/PCA.py`, value from `HP_list.py:99` |
| Classical | Isolation Forest, 25 trees, 256 samples, 0.8 of the features | flattened window | `.../models/IForest.py`; 25 and 0.8 from `HP_list.py:97`, 256 is the library default |
| Deep | **USAD**, latent 40, α 0.1, β 0.9 | window, **min-max** scaled | `reference/M2N2/cfgs/model/USAD.yaml` |
| Deep | **LSTM-AE**, hidden 128 (the yaml's `latent_dim`), 1 layer (Malhotra et al.'s depth), dropout 0.1 | window | `reference/M2N2/cfgs/model/LSTMEncDec.yaml` for hidden and dropout |
| Deep, comparison only | MLP, latent 128 | window | `reference/M2N2/models/MLP.py`, identical to CANDI's `modeling_mlp.py` |

USAD and LSTM-AE are the detectors the thesis adapts, under both M2N2 and CANDI. MLP is the
backbone both adaptation papers ran; it stays in the code to check the ports against their
published numbers, and is off in the thesis grid (`--models mlp` turns it on).

USAD alone takes min-max input: its decoder ends in a Sigmoid, and its author's thesis
(tel-03681871) states that all series are min-max normalised. Under standard scaling the
Sigmoid cannot reach any value outside [0, 1], putting a floor of `(|x| − 1)²` under the
reconstruction error of ordinary normal windows.

The classical detectors read flattened raw windows, matching the TSB-AD wrappers; they are
comparison detectors, so only S1 and S3 apply to them (they have nothing to adapt). A
nine-statistic feature input (mean, std, max, min, range, first, last, delta, slope) exists
as a declared ablation — it is this project's own construction, not an upstream baseline.
M2N2 ships no classical baseline at all.

### Adaptation

- **M2N2** — a detrending module plus a masked update. `μ_t ← γ·μ_{t−w} + (1−γ)·μ̂` at
  γ = 0.99; the model reconstructs `X − μ_t` and adds the trend back. Updates use plain
  SGD, one step per batch, on the timesteps the current threshold calls normal. The gate
  and the prediction are the same threshold by design.
- **CANDI** — false-positive mining plus a structure-aware adapter. Reference sets come
  from a validation split; a test window joins the adaptation set when its squared
  Mahalanobis distance in latent space falls below `χ²_d(0.05)` of a reference set, and
  updates run once 16 samples have accumulated. The backbone stays frozen while two SANA
  side-networks train. Their ablation shows mining without SANA degrades, so both ship
  together or neither does.

### Evaluation

AUPRC and AUROC rank detectors, since they need no threshold. Point-wise F1, precision,
recall, event recall and detection delay at `target_fpr` judge the system, which is where
the thresholding contribution appears. F1-PA appears in one comparability table with a
caveat citing Kim et al. (arXiv:2109.05257), who show a random score reaches
state-of-the-art under point adjustment. The evaluation unit is the timestep.

Results are reported per machine with simple, macro and micro aggregation, and σ across
machines and across three seeds. SMD's anomaly rate ranges from 0.21% to 7.83% across its
28 machines, and Alves measure σ across machines of 0.28–0.34; a single averaged F1 hides
more than it shows.

---

## Parameters and where each comes from

Method-specific parameters take their own paper's value. Parameters shared by several
sources are reconciled by reasoning from all of them.

| Parameter | M2N2 | CANDI | Chosen | Why |
|---|---|---|---|---|
| window | 5 on SMD (12 is a default never run on SMD) | 10 | 10 | CANDI's SMD value; M2N2's 5 is paired with a latent of 16 |
| stride train / test | 5 / 5 on SMD | 1 / 1 | 1 / 1 | overlap gives more training windows; test windows overlap and each is scored on its last row (OmniAnomaly's protocol), so every row from the `window`-th on has one score. The M2N2 reproduction preset keeps its tiled stride |
| train batch / epochs | 8 on SMD (64 is the yaml/SWaT default) / 10 (USAD's SMD script: 30) | 256 / 30 | 256 / 30, early stopping | CANDI's pair; training loss is still falling at epoch 10. Early stopping on the calibration tail (patience 5, minimum improvement 1e-4) keeps the best epoch; USAD ignores it and trains all epochs |
| train optimizer | AdamW 1e-3, wd 0 (Adam for LSTM-AE and USAD) | Adam 1e-4, wd 1e-4 | AdamW 1e-3, wd 0 (Adam for LSTM-AE and USAD) | M2N2's, kept |
| TTA batch | 1 | 256 | M2N2 1, CANDI 256 | each method's own; at batch 256 M2N2 keeps almost none of its gain (vault check, one seed) |
| TTA optimizer | plain SGD, 1 step per batch | SGD, momentum 0.9, Nesterov | each keeps its own | method knob |
| TTA learning rate | 1e-3 yaml default (SWaT); 0.05–0.1 per SMD machine, grid-searched on test F1 | 0.01 from TSB-AD's `Optimal_Multi_algo_HP_dict` (`HP_list.py:122`), a tuned table; its own config says 1e-4; its scripts use 0.001–0.1 per machine and α | 0.01 for both | provisional: plain SGD at test time needs a larger value than Adam's 1e-3 at training for the same step (reasoning, not measured); inside M2N2's cross-dataset range, equal to CANDI's. Neither source covers USAD or LSTM-AE. Revisited under stride 1, with `gamma` 0.99 and the CANDI values |
| CANDI steps / gating / α | — | 5 / 0.5 from the same TSB-AD table (`HP_list.py:122`); α ∈ {0.5, 1, 5} | 5 / 0.5 / 5 | provisional; α = 5 is one of the three values the paper reports (0.5, 1, 5) |
| SANA | — | `TCN_iTrans` (temporal convolution + inter-variable attention) | `TCN_iTrans` | what the paper describes |
| scaler | std | standard | standard, **min-max for USAD** | scaling is part of USAD's design |
| validation split | none | 0.8 / 0.2 | 0.2 chronological | CANDI needs it; it also removes LSTM-AE's Mahalanobis statistics being fitted on memorised training errors |
| threshold calibration | training statistics | 99.5th percentile of validation | validation | training scores are what the optimizer minimised, so their quantile is optimistically tight |
| seeds | 2023 | 3 seeds | 2023, 2024, 2025 (`--seeds`; the default is the single seed 2023) | one run is not reportable |

Both references tune their test-time settings per machine, and CANDI selects them against
test labels. Those values are not inherited — a per-machine tuned knob inside the arm being
measured would confound it. Where a paper and its code disagree, the paper is followed.

The threshold family is this project's own. Several shared values have no single upstream
source: `pot_init_quantile` 0.98 and `target_fpr` 0.01 are this project's choices,
LSTM-AE's hidden size and dropout come from M2N2's model file rather than the LSTM-AE paper,
and USAD's latent size 40 is the yaml default (M2N2's own SMD scripts use 38,
`reference/M2N2/scripts/baselines/test/USAD.sh:8`).
The vault's *Provenance of M2N2 and CANDI parameters* and *Provenance of detector and
threshold parameters* notes (`research/Dynamic AD/documentation/`) list each value with
its source or the lack of one.

### Reproduction

Before the thesis grid runs, the ports are checked against the CANDI paper's own SMD numbers
(arXiv:2604.01845, Tables 1, 2 and 7: SMD_1-7, 1-8, 2-1, 2-4 and 3-2, MLP backbone, window
10, stride 1, batch 256, alpha 0.5, 1 and 5), which report the pretrained model, M2N2 and
CANDI side by side. The preset is `tsad/configs/repro_candi.py` (its runs land under `runs/repro_candi/`, apart from
the thesis cells); each value is cited
to the paper or to a line under `reference/CANDI/`. The paper's settings are followed where
it states them (pretraining Adam at lr 1e-3, cosine schedule, 30 epochs) and the CANDI code
where it is silent (L2 weight decay 1e-4, warm-up, best validation epoch). The pretrained
backbone (S1) is checked before adaptation (S2); AUROC and AUPRC decide, F1 is reported.
`alpha` is the percentile of the validation scores that sets CANDI's F1 threshold
(`reference/CANDI/threshold.py:32`), not an anomaly ratio. The M2N2 paper's own tables are
no longer a target: CANDI's M2N2 row runs M2N2's loss and gate inside CANDI's pipeline, with
different numbers, and M2N2 as CANDI ran it is `TTAConfig(protocol="candi")`. The checks,
their pass line and the paper's numbers are in the vault
(`research/Dynamic AD/decisions/2026-09-23-reproduction-checks-verify-the-ports.md`,
`notes/candi-paper-smd-numbers-2026-10-11.md`).

---

## Running

```powershell
.\.venv\Scripts\Activate.ps1
python run.py                                              # uses configs/baseline.py
python run.py --preset baseline --scenario s1,s3 --machine 3-4
python run.py --preset baseline --models lstm_ae,usad
python run.py --set train.epochs=1 --set models.ae_lstm.params.hidden=64
```

`--set path=value` (repeatable) reaches any config field by dotted path; values are read
as the field's type, lists are comma-separated (`--set scenarios=s1,s3`), and an unknown
path or bad value stops the run before it starts (`tsad/overrides.py`).

Without activating the venv: `.\.venv\Scripts\python.exe run.py ...`. Configuration is the typed `ExperimentConfig` in `tsad/config.py` with presets in
`tsad/configs/`; CLI flags override a preset through `dataclasses.replace`. There are no
environment variables and no JSON configuration.

The CANDI reproduction check (one seed, writes under `scratch/repro/results/`, never
under `runs/`):

```powershell
python scratch/repro/candi_check.py --machine 1-8,2-1        # S1: the pretrained row
python scratch/repro/candi_check.py --machine 2-1 --s2       # S1 + FPM and SANA
```

Results land in `runs/<dataset>/<machine>/<models>/[<tta>]/[detrend]/metrics.csv` (the `detrend` folder is there when `tta.detrend` is on) with per-scenario
artifact folders beside it.

---

## Repository layout

Two packages, one dependency rule: **`experiments/` imports `tsad/`, never the reverse.**

```
tsad/              library — knows nothing about the scenarios
  config.py          typed ExperimentConfig
  configs/           presets (baseline; reproduction presets live in experiments/repro/)
  data/              load → scale → window
  detectors/         one file per detector + registry.py
  adaptation/        M2N2 and CANDI strategies
  thresholds/        static and streaming policies
  evaluation/        metrics (point-wise, ranking, debug diagnostics)
  reporting/         figure builders, result tables, cross-machine aggregation
experiments/       composition — the only place S1…S4 exist
  cells/             s1_offline; streaming (S2 and S4-gate are one loop, with switches for
                     adaptation and threshold policy); s3_threshold (S3 replays S1's stored
                     scores through the streaming threshold)
  runner.py          ExperimentPipeline: load → preprocess → fit → score → cells → evaluate → save
  cli.py, overrides.py, sweep.py     argument parsing, preset + --set resolution, the
                     seed × machine × model loop (what run.py calls)
  fitting.py, gate.py, policies.py  detector fitting, TTA gate calibration, streaming
                     threshold-policy building, pulled out of the runner
  artifacts.py, results.py, run_folder.py, seeding.py   run folder + config.json, result
                     rows and metrics.csv, saved arrays/plots, the one seeding call
  repro/             the CANDI paper's reproduction preset and its pass/fail verdict
run.py             thin CLI entry point; argument parsing and the sweep loop live in experiments/
tests/
tools/             verify_saved_runs.py, recomputes every saved metrics.csv row from its arrays
data/              SMD and ASD raw series
runs/              results and artifacts
scratch/           throwaway diagnostics, not pipeline code (repro/, diag/, _archive/)
reference/         M2N2, CANDI, OmniAnomaly and telemanom, vendored read-only as protocol specs
```

The split follows TSB-AD, which separates its `TSB_AD/` library from `benchmark_exp/` and
reaches detectors through a registry — it is vendored here at
`reference/CANDI/TSB-AD/` and is the benchmark CANDI's own evaluation runs on.

`reference/` is the source of truth for every protocol question. It is never edited.

---

## References

**Adaptation**
- Kim, Kim, Yoo & Woo. *When Model Meets New Normals: Test-Time Adaptation for Unsupervised
  Time-Series Anomaly Detection.* AAAI 2024. arXiv:2312.11976. Vendored at `reference/M2N2/`.
- *CANDI: Curated Test-Time Adaptation for Multivariate Time-Series Anomaly Detection Under
  Distribution Shift.* arXiv:2604.01845. Vendored at `reference/CANDI/`.

**Thresholding**
- Siffer, Fouque, Termier & Largouët. *Anomaly Detection in Streams with Extreme Value
  Theory.* KDD 2017. SPOT and DSPOT.
- Hundman, Constantinou, Laporte, Colwell & Soderstrom. *Detecting Spacecraft Anomalies
  Using LSTMs and Nonparametric Dynamic Thresholding.* KDD 2018. arXiv:1802.04431.

**Evaluation and benchmarking**
- Alves, Martins, Pinho & Gouveia. *Revisiting OmniAnomaly for Anomaly Detection:
  Performance Metrics and Comparison with PCA-based Models.* arXiv:2603.18985. No public code.
- Kim, Choi, Choi, Lee & Yoon. *Towards a Rigorous Evaluation of Time-Series Anomaly
  Detection.* AAAI 2022. arXiv:2109.05257. The point-adjustment critique.
- Su, Zhao, Niu, Liu, Sun & Pei. *Robust Anomaly Detection for Multivariate Time Series
  through Stochastic Recurrent Neural Network.* KDD 2019. OmniAnomaly and the SMD dataset.
  Vendored at `reference/OmniAnomaly/`.

**Detectors**
- Audibert, Michiardi, Guyard, Marti & Zuluaga. *USAD: UnSupervised Anomaly Detection on
  Multivariate Time Series.* KDD 2020.
- Malhotra, Ramakrishnan, Anand, Vig, Agarwal & Shroff. *LSTM-based Encoder-Decoder for
  Multi-sensor Anomaly Detection.* 2016. arXiv:1607.00148.
- Liu, Ting & Zhou. *Isolation Forest.* ICDM 2008.
- Shyu, Chen, Sarinnapakorn & Chang. *A Novel Anomaly Detection Scheme Based on Principal
  Component Classifier.* ICDM Workshop 2003.
- Liu & Paparrizos. *TSB-AD.* The Isolation Forest and PCA wrappers used here, vendored
  inside `reference/CANDI/TSB-AD/`.

---

Design decisions, the upstream parameter audit and the restructure plan live outside this
repository, in the knowledge vault under `research/Dynamic AD/`.
