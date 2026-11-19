# Dynamic Thresholding with Test-Time Adaptation for Server Anomaly Detection

Research pipeline for multivariate time-series anomaly detection on the Server Machine
Dataset (SMD). The question it measures is whether **streaming thresholds and test-time
adaptation help each other**, or whether either alone accounts for the gain.

> **Status.** Parameters, detector roster, threshold family and the four-cell design
> described below are wired in code. The thesis setting is `tsad/configs/thesis.py`, which spells out
> every value it uses; the dataclass defaults in `tsad/config.py` are M2N2's own setting (the `m2n2` preset, S1 and S3,
> adaptation off until `tta.enabled` is turned on), and `candi` is the CANDI paper's. Claims about the papers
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
| S2 | static | on | frozen `tau` (with `s2_gate_per_threshold`, each static row's own S1 threshold, one stream per row) |
| S3 | streaming | off | — |
| S4-gate | streaming | on | the streaming threshold |

S4-gate is the coupling condition: when a stream drifts upward, a frozen gate is exceeded
by nearly every window, the update mask empties and adaptation stops when it is most
needed. The gap between S4-gate and S2 (frozen gate, static threshold) and S3 (streaming
threshold, no adaptation) is the headline measurement.

The gate described above is M2N2's. CANDI selects whole windows by its own rule: a latent
distance test plus a score test against its own threshold (the (100 − α)th percentile of
validation scores). In S4-gate the streaming threshold's call replaces that score
test (`tsad/adaptation/candi.py`, `CANDIStrategy.curate`).
With `ThresholdConfig.s2_gate_per_threshold`, S2 mirrors that for the static rows: the update is gated by the S1 threshold of
each row (q95, POT, best-F1 oracle), one adaptation stream per row, and a row is read on the stream its own gate produced.
For CANDI the row's threshold, on window-mean scores, replaces its own score threshold in the same way. Without the setting, CANDI's S2 is one stream under its own threshold.

### Thresholds

Four reported policies, forming a 2×2 of static/streaming × parametric/non-parametric,
plus an oracle ceiling that is never compared as a peer.

| | Non-parametric | Extreme-value |
|---|---|---|
| **Static** | quantile of validation scores (q95 in the thesis) | POT |
| **Streaming** | NDT (not in the thesis run) | DSPOT, `rdspot` |
| **Ceiling** | best-F1 oracle: the threshold with the best raw F1 on the test scores (CANDI's `best_f1`; uses test labels) | |

- **Quantile** — the `1 − target_fpr` quantile of the validation scores by default (q99); the thesis lists `q95` explicitly,
  and an explicit `qNN` entry is its own level (`tsad/thresholds/registry.py`). Upstream has it as `th_q99`
  (`reference/M2N2/Exp/Tester.py:107`).
- **POT** — as OmniAnomaly implements it (`reference/OmniAnomaly/omni_anomaly/eval_methods.py:120`):
  `SPOT(q)` run with `dynamic=False`, threshold reported as `-mean(thresholds)`, scores
  negated via `min_extrema=True`. OmniAnomaly itself tunes its initial level per SMD
  group — 0.0050, 0.0075, 0.0001 for groups 1, 2, 3 — with risk `q = 1e-3`. **Declared
  divergence:** this project uses one shared `pot_init_quantile` (0.98 in `config.py`, 0.95 in the `thesis` preset; the 0.98 quantile
  is the same calibration point once its `min_extrema` negation is accounted for,
  `tsad/thresholds/static.py`'s `PotPolicy`) and one shared `target_fpr = 0.01` (`ThresholdConfig.target_fpr`) for every
  machine, not a per-group tuned level — the same reasoning as the TTA learning rate
  below: a per-machine-group tuned knob inside the arm being measured would confound it.
- **DSPOT** — Siffer et al., KDD 2017. Three parameters, `DSPOT(X, n, d, q)`: calibration
  batch `n`, drift depth `d` where SPOT runs on `X_i − mean(last d values)`, risk `q`. The
  paper runs n = 1000–2000 and d ∈ {10, 50, 450}, and states that n is not a sensitive
  parameter. **As used here (`thesis`):** initial quantile 0.95, risk 0.01, depth `d = 1440` (one day of minutes; the paper's runs stop at 450),
  calibrated on the validation split only (the initial threshold is never refreshed on the stream).
  In S4-gate the same DSPOT, at risk 0.01, decides what the adapter learns from and makes the
  reported predictions (`gate_risk` unset).
- **`rdspot`** — this project's own addition, not Siffer's, in the `thesis` run beside plain DSPOT (it replaced NDT). Plain DSPOT with two corrections. Every hour, a one-sided CUSUM raises the extreme quantile a little
  after an hour with a near alarm (an excess within the peaks' Q3 + 3 IQR) and lets it back down after a quiet hour,
  never below plain DSPOT (`rdspot_eta = 0.1`, allowance the validation's share of alarm hours). At most once a
  day, a trigger refits DSPOT: too low when every hourly median of the last day is over the threshold (DSPOT
  calibrated again on that day), too high when the last day had no alarm, moved down against the 7 days before, and
  the threshold sits above max(day max, normal daily peak of the 7 days) + 3 IQR of the day, where the normal daily peak
  is the highest daily maximum within median + 3 MAD of the 7 (Hampel identifier, Leys et al. 2013); DSPOT is then
  refitted on that day alone. Too low only raises the threshold, too high only lowers it. `rdspot_hour = 60`, `peak_fence_days = 7`
  (`tsad/thresholds/rdspot.py`, `RDspotPolicy`).
- **NDT** — Hundman et al., arXiv:1802.04431. EWMA-smoothed errors over `h = 1440` (telemanom's
  2100 scaled to one day of one-minute SMD rows, with batch 60 (one hour), smoothing span 60 and error buffer 60);
  `ε = μ(e_s) + z·σ(e_s)` with `z ∈ {2.5 … 10.0}` (telemanom's code searches 2.5 … 11.5 and falls back to 12; ours follows the code) chosen by
  `argmax [Δμ/μ + Δσ/σ] / (|e_a| + |E_seq|²)`; pruning at `p = 0.13`. Pruning is not
  optional — without it their precision falls from 87.5% to 48.9%.

A single `target_fpr = 0.01` (`ThresholdConfig.target_fpr`) derives the risk levels of POT and DSPOT and the default quantile.
NDT has no false-alarm parameter and is exempt by construction.

### Detectors

| Role | Model | Input | Source |
|---|---|---|---|
| Classical | PCA, `n_components` 0.25 (the fraction of variance kept: 1 or 2 components of 380 on SMD) | flattened window | `reference/CANDI/TSB-AD/TSB_AD/models/PCA.py`, value from `HP_list.py:99` |
| Classical | Isolation Forest, 25 trees, 256 samples, 0.8 of the features | flattened window | `.../models/IForest.py`; 25 and 0.8 from `HP_list.py:97`, 256 is the library default |
| Deep | **USAD**, latent 38, α 0.1, β 0.9 | window | α, β: `reference/M2N2/cfgs/model/USAD.yaml`; latent 38 is the USAD paper's SMD value (Table 7) and M2N2's SMD scripts (`scripts/baselines/train/USAD.sh`), where the yaml has 40 |
| Deep | **LSTM-AE**, hidden 64, 1 layer (Malhotra et al.'s depth), dropout 0.1 (inert with one layer) | window | hidden 64 lies in Malhotra et al.'s 40 to 90 (Table 2), where M2N2's yaml has 128; dropout from `reference/M2N2/cfgs/model/LSTMEncDec.yaml` |
| Deep, comparison only | MLP, latent 128 | window | `reference/M2N2/models/MLP.py`, identical to CANDI's `modeling_mlp.py` |

MLP, USAD and LSTM-AE are the detectors the thesis adapts, under M2N2 and CANDI; all five detectors are on in the `thesis`
preset. MLP is the backbone both adaptation papers ran, and the one the ports are checked on against their published
numbers. In the `m2n2` preset MLP is off (`--models mlp` turns it on).

USAD reads the same standard-scaled windows as the others, with its sigmoid decoder kept.
Its author's thesis (tel-03681871) and M2N2's scripts min-max normalise, but the min-max fit on the
training portion leaves test values up to hundreds of ranges outside [0, 1], where the sigmoid cannot
follow: S1 AUROC averaged 0.661 on 1-1, 1-4, 1-7 and 3-2, against 0.790 with the standard scaler.

The classical detectors read flattened raw windows, matching the TSB-AD wrappers; they are
comparison detectors, so only S1 and S3 apply to them (they have nothing to adapt). A
nine-statistic feature input (mean, std, max, min, range, first, last, delta, slope) exists
as a declared ablation — it is this project's own construction, not an upstream baseline.
M2N2 ships no classical baseline at all.

### Adaptation

- **M2N2** — a detrending module plus a masked update. `μ_t ← γ·μ_{t−w} + (1−γ)·μ̂` at
  γ = 0.99; the model reconstructs `X − μ_t` and adds the trend back. Updates run one step per
  batch on the timesteps the current threshold calls normal. The gate and the prediction are the
  same threshold by design. In its own setting (`tta.protocol="m2n2"`, the `m2n2` preset) the
  batch is 1 and the optimizer plain SGD; the thesis runs it as CANDI ran it (`protocol="candi"`: batch 256,
  momentum SGD) with a detrender whose trend takes only the positions the gate passed (`detrend_gated`).
- **CANDI** — false-positive mining plus a structure-aware adapter. Reference sets come
  from a validation split; a test window joins the adaptation set when its squared
  Mahalanobis distance in latent space falls below `χ²_d(0.05)` of a reference set, and
  updates run once 16 samples have accumulated. The backbone stays frozen while two SANA
  side-networks train. Their ablation shows mining without SANA degrades, so both ship
  together or neither does.

### Evaluation

AUPRC and AUROC rank detectors, since they need no threshold. Point-wise F1, precision,
recall and detection delay at the thresholds above judge the system, which is where
the thresholding contribution appears. F1-PA appears in one comparability table with a
caveat citing Kim et al. (arXiv:2109.05257), who show a random score reaches
state-of-the-art under point adjustment. The evaluation unit is set by `score_protocol`: the
thesis uses `window_mean` (CANDI's unit: one score per window, the mean of its position scores,
against a window label that is anomalous if any of its rows is); the `m2n2` preset uses
`per_position` (each window scored on its last row).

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
| stride train / test | 5 / 5 on SMD | 1 / 1 | 1 / 1 | overlap gives more training windows. The thesis scores each window as one unit (`score_protocol="window_mean"`, CANDI's); the `m2n2` preset scores each window on its last row (OmniAnomaly's protocol) and its reproduction keeps M2N2's tiled stride |
| train batch / epochs | 8 on SMD (64 is the yaml/SWaT default) / 10 (USAD's SMD script: 30) | 256 / 30 | 256 / 30 | CANDI's pair; training loss is still falling at epoch 10. The thesis keeps the best validation-tail epoch, checked every 5 (`best_every`), and never stops early (`patience` None); the `m2n2` preset's default is early stopping (patience 5, minimum improvement 1e-4) |
| train optimizer | AdamW 1e-3, wd 0 (Adam for LSTM-AE and USAD) | Adam 1e-4 in its code (the paper states 1e-3), wd 1e-4 | thesis: Adam 1e-3, wd 1e-4, 5-epoch warm-up then cosine (`lr_schedule="candi"`); `m2n2` preset: AdamW 1e-3, wd 0 | the thesis pretrains with CANDI's recipe so its backbone equals the one the CANDI paper adapts |
| TTA batch | 1 | 256 | thesis: 256 for both; `m2n2` preset: M2N2 1 | the thesis runs M2N2 as CANDI ran it (`protocol="candi"`); at batch 256 M2N2 keeps almost none of its gain (vault check, one seed) |
| TTA optimizer | plain SGD, 1 step per batch | SGD, momentum 0.9, Nesterov | thesis: momentum SGD for both; `m2n2` preset: M2N2's plain SGD | follows the protocol above |
| TTA learning rate | 1e-3 yaml default (SWaT); 0.05–0.1 per SMD machine, grid-searched on test F1 | 0.01 from TSB-AD's `Optimal_Multi_algo_HP_dict` (`HP_list.py:122`), a tuned table; its own config says 1e-4; its scripts use 0.001–0.1 per machine and α | thesis: M2N2 0.01, CANDI 0.03; `m2n2` preset: 0.01 | M2N2's 0.01 is untuned: plain SGD at test time needs a larger value than Adam's 1e-3 at training for the same step (reasoning, not measured), inside M2N2's cross-dataset range. CANDI's 0.03 is `thesis.py`'s value with no recorded reason. Neither source covers USAD or LSTM-AE |
| CANDI steps / gating / α | — | 5 / 0.5 from the same TSB-AD table (`HP_list.py:122`); α ∈ {0.5, 1, 5} | thesis: 5 / 0 / 5; `candi` preset: the paper's per-machine values | the thesis starts SANA's side-networks closed (gating 0) and skips false-positive mining for USAD and LSTM-AE (`fpm_off_for`), whose latent the chi-square cut-off was not set for; α = 5 is one of the three values the paper reports (0.5, 1, 5) |
| SANA | — | `TCN_iTrans` (temporal convolution + inter-variable attention) | `TCN_iTrans` | what the paper describes |
| scaler | std | standard | standard | min-max left USAD's test values far outside [0, 1] |
| validation split | none | 0.8 / 0.2 | 0.2 chronological | CANDI needs it; it also removes LSTM-AE's Mahalanobis statistics being fitted on memorised training errors |
| threshold calibration | training statistics | 99.5th percentile of validation | validation | training scores are what the optimizer minimised, so their quantile is optimistically tight |
| seeds | 2023 | 3 seeds | 2023, 2024, 2025 (`--seeds`; the default is the single seed 2023) | one run is not reportable |

Both references tune their test-time settings per machine, and CANDI selects them against
test labels. Those values are not inherited — a per-machine tuned knob inside the arm being
measured would confound it. Where a paper and its code disagree, the paper is followed.

The threshold family is this project's own. Several shared values have no single upstream
source: `pot_init_quantile` (0.98 default, 0.95 in the thesis preset) and `target_fpr` 0.01 are this project's choices,
LSTM-AE's dropout comes from M2N2's model file rather than the LSTM-AE paper (its hidden
size 64 lies in the paper's 40 to 90), and USAD's latent size 38 is the USAD paper's SMD value.
The vault's *Provenance of M2N2 and CANDI parameters* and *Provenance of detector and
threshold parameters* notes (`research/Dynamic AD/documentation/`) list each value with
its source or the lack of one.

### Reproduction

Before the thesis grid runs, the ports are checked against the CANDI paper's own SMD numbers
(arXiv:2604.01845, Tables 1, 2 and 7: SMD_1-7, 1-8, 2-1, 2-4 and 3-2, MLP backbone, window
10, stride 1, batch 256, alpha 0.5, 1 and 5), which report the pretrained model, M2N2 and
CANDI side by side. The preset is `tsad/configs/candi.py` (its runs land under `runs/repro_candi/`, apart from
the thesis cells); each value is cited
to the paper or to a line under `reference/CANDI/`. The paper's settings are followed where
it states them (pretraining Adam at lr 1e-3, cosine schedule, 30 epochs) and the CANDI code
where it is silent (L2 weight decay 1e-4, warm-up, best validation epoch). The pretrained
backbone (S1) is checked before adaptation (S2); AUROC and AUPRC decide, F1 is reported.
`alpha` is the percentile of the validation scores that sets CANDI's F1 threshold
(`reference/CANDI/threshold.py:32`), not an anomaly ratio. The M2N2 paper's own tables are
no longer a target: CANDI's M2N2 row runs M2N2's loss and gate inside CANDI's pipeline, with
different numbers, and M2N2 as CANDI ran it is `TTAConfig(protocol="candi")`. The checks,
their pass line and the paper's numbers are in the vault under `research/Dynamic AD/`.

---

## Running

```powershell
.\.venv\Scripts\Activate.ps1
python run_all.py                                          # the whole run, from the variables at the top of run_all.py
python run.py                                              # one preset, flags on the command line (uses configs/thesis.py)
python run.py --preset m2n2 --scenario s1,s3 --machine 3-4
python run.py --preset thesis --models lstm_ae,usad
python run.py --set train.epochs=1 --set models.ae_lstm.params.hidden=64
```

There are three presets, each a set of parameter values and nothing about which run uses them: `m2n2` (M2N2's own setting),
`candi` (the CANDI paper's SMD setting, per-machine tuned values included) and `thesis` (the thesis setting, nothing tuned per
machine). `run_all.py` is the one file to edit for a run: the preset, the run group, the seed, the machines, and one arm per
adapter with its scenarios, models and overrides. The frozen cells (S1, S3) do not depend on the adapter, so they sit in one
arm only.

`--set path=value` (repeatable) reaches any config field by dotted path; values are read
as the field's type, lists are comma-separated (`--set scenarios=s1,s3`), and an unknown
path or bad value stops the run before it starts (`tsad/overrides.py`).

Without activating the venv: `.\.venv\Scripts\python.exe run.py ...`. Configuration is the typed `ExperimentConfig` in `tsad/config.py` with presets in
`tsad/configs/`; CLI flags override a preset through `dataclasses.replace`. There are no
environment variables and no JSON configuration.

The CANDI reproduction check (one seed by default; each run is placed under `runs/repro_candi/<group>/`, apart
from the thesis cells, and the verdict csv under `scratch/repro/results/`):

```powershell
python scratch/repro/candi_check.py --machine 1-8,2-1        # S1: the pretrained row
python scratch/repro/candi_check.py --machine 2-1 --s2       # S1 + FPM and SANA
```

Results land in `runs/[<run_group>/]<dataset>/<machine>/<model>/`: one `metrics.csv` for every adapter's rows, one flat folder per
result named `<scenario>[_<adapter>]_<threshold>` (`s1_q95`, `s2_m2n2_pot`, `s2_candi_q95`, `s3_dspot`, `s4_m2n2_ndt`), and a
`config_<adapter>.json` and `run_log_<adapter>.txt` per run. The whole run's log is `runs/<run_group>/run_log.txt`.
A run replaces the rows it produced again (same scenario, threshold, model and seed) and keeps the other adapters' rows, so a run
with another detrend setting needs its own `run_group`.

The `metrics.csv` columns that are not self-explanatory: `Anomaly contamination` is the share of the stream's anomalous windows
the adaptation trained on (0 when nothing adapts); `Update ratio` the share of all windows it trained on; `Recall PA` the
point-adjusted recall, the share of anomalous points inside a detected segment; `Composite F-score` the harmonic mean of point
precision and `Recall PA`; `Event recall` the share of anomaly segments with at least one flag; `Detection delay (min)` and
`Relative detection delay` the minutes from a detected segment's start to its first flag, and that delay over the segment's
length; `FPR` is the rate on normal test points
beside the `Target FPR` the policy aimed at.

---

## Repository layout

Two packages, one dependency rule: **`experiments/` imports `tsad/`, never the reverse.**

```
tsad/              library — knows nothing about the scenarios
  config.py          typed ExperimentConfig
  configs/           presets: m2n2, candi, thesis
  data/              load → scale → window
  detectors/         one file per detector + registry.py
  adaptation/        M2N2 and CANDI strategies
  analysis/          train-to-test shift measures (shift.py and its plots)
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
  repro/             the pass/fail verdict of the CANDI reproduction (its preset is tsad/configs/candi.py)
run.py             thin CLI entry point; argument parsing and the sweep loop live in experiments/
run_all.py         the whole run, configured by the variables at its top (preset, run group, seeds, machines, arms)
tests/             plain scripts, `python tests/<file>.py`
tools/             verify_saved_runs.py, recomputes every saved metrics.csv row from its arrays;
                   shift_figures.py, the input and score shift per machine (runs/shift_paper/);
                   threshold_figures.py, the S1 and S3 thresholds per machine and model (into each model folder)
data/              SMD and ASD raw series
runs/              results and artifacts
scratch/           throwaway diagnostics, not pipeline code (index in scratch/INDEX.txt; repro/ is the CANDI
                   reproduction drivers, _trash/ what was cleared out)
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

Design notes, the upstream parameter audit and the restructure plan live outside this
repository, in the knowledge vault under `research/Dynamic AD/`.
