# Dynamic Thresholding with Test-Time Adaptation for Server Anomaly Detection

Research pipeline for unsupervised multivariate anomaly detection on the Server Machine Dataset (SMD). It measures what
test-time adaptation (TTA), a dynamic threshold, and the two together each contribute, as an ablation study: one
component changes at a time, and every comparison is repeated on every detector. Training, threshold calibration and
adaptation use no labels; the test labels are used only for evaluation.

The thesis setting is `tsad/configs/thesis.py`, and `run_all.py` is the thesis run.

---

## Scenarios

Four scenarios cross two choices: a static model (weights frozen after training) or a model updated by TTA during the
test stream, and a static threshold (calibrated once) or a dynamic threshold (updated during the stream).

| Scenario | Models | Adaptation | Threshold | Compared against |
|---|---|---|---|---|
| S1 | PCA, Isolation Forest, MLP autoencoder, USAD | none | q95, POT, two oracle thresholds | reference |
| S2 | MLP autoencoder, USAD | M2N2, CANDI | q95, POT, each also selecting its own adaptation data | S1, same threshold |
| S3 | PCA, Isolation Forest, MLP autoencoder, USAD | none | DSPOT, R-DSPOT | S1 with POT; R-DSPOT also against DSPOT (exploratory) |
| S4 | MLP autoencoder, USAD | M2N2, CANDI | DSPOT, R-DSPOT, whose alarms also select the adaptation data | S2 with POT (main), S3 same threshold (supporting) |

In S2 each static threshold runs its own adaptation stream, with that row's S1 threshold as the fixed selection
threshold (`s2_gate_per_threshold`). In S4 one dynamic threshold both raises the alarms and selects the data the model
learns from: a window passes when the threshold calls it normal. S4 differs from S2 only in its threshold. DSPOT and
R-DSPOT are compared against POT because all three are extreme-value thresholds with the same initial level and risk, so
the difference comes only from the updates during the stream. The oracle thresholds exist only in S1.

## Data and preprocessing

- **SMD** (Su et al., 2019): 28 machines, 38 features, one row per minute, train and test halves, labels on the test
  half only. Each machine is processed separately with its own model and thresholds.
- The train half is split chronologically into **fit** (80%) and **validation** (20%), CANDI's ratio. Fit trains the
  model and the scaler; validation only calibrates the thresholds.
- NaN and infinite values become 0. A standard scaler fitted on the fit part is applied to all parts. A feature that
  is constant on the fit part keeps a scale of 1.
- Sliding windows of length 10 with stride 1 (CANDI's SMD value). A window is anomalous if any of its rows is.
- PCA and Isolation Forest score the flattened window (10 × 38 = 380 values). The MLP autoencoder and USAD score each
  position, and the window score is the mean over its 10 positions (`score_protocol="window_mean"`, CANDI's protocol).

## Detectors

| Model | Setting | Source |
|---|---|---|
| PCA | 0.25 of the variance kept (1–2 components of 380), PyOD score | TSB-AD entry |
| Isolation Forest | 25 trees, 256 samples per tree, 80% of the features per tree | 25 and 0.8 from TSB-AD; 256 from Liu et al. (2008) |
| MLP autoencoder | 380 → 190 → 95 → 128 → 95 → 190 → 380, ReLU, linear output; Adam 1e-3, weight decay 1e-4, batch 256, 5-epoch warm-up then cosine, 30 epochs, MSE; the checkpoint with the lowest validation MSE among epochs 5, 10, …, 30 | M2N2's architecture, CANDI's training recipe |
| USAD | latent 38, sigmoid decoder, α 0.1, β 0.9; two Adam 1e-3, weight decay 1e-4, flat learning rate, batch 256, 30 epochs; the epoch with the lowest training loss | latent 38 from Audibert et al. (2020); α, β and the epoch rule from M2N2 |

PCA and Isolation Forest cannot be adapted by gradient, so they run in S1 and S3 only. Every model is trained with seed
2023, except in the seed check. An LSTM autoencoder is also in the library and the preset but is not part of the thesis
run.

## Thresholds

Every threshold is calibrated on the validation window scores. For a dynamic threshold that calibration is the
starting state, updated during the stream.

| Threshold | Setting |
|---|---|
| q95 | 95th percentile of the validation scores (CANDI's α = 5) |
| POT | initial level at the 95th percentile, risk q = 0.01; GPD fitted by SciPy's numerical MLE; falls back to the 99th percentile below 10 peaks |
| DSPOT | same initial level and risk as POT, drift depth d = 1440 (one day of minutes) (Siffer et al., 2017); calibrated on the relative scores (each score minus the mean of the d before it), so it needs at least d + 20 validation scores; the threshold stays at the initial level u below 10 peaks |
| R-DSPOT | DSPOT plus an hourly CUSUM and a daily refit (below) |
| Oracle F1-C, oracle F1 | the single static threshold on the S1 scores with the best F1-C or F1-score on the test labels; S1 only, an empirical ceiling, not usable in practice |

The 0.01 risk is shared by every risk-based threshold, so they aim at the same alarm budget (`ThresholdConfig.target_fpr`).

**R-DSPOT** (Recalibrated DSPOT) is this project's modification of DSPOT, not part of the original method
(`tsad/thresholds/rdspot.py`). The per-step alarm decision stays DSPOT's. R-DSPOT adds rules for when the threshold is
refitted, and on which data:

- **Gradual recalibration.** The threshold is τ = M + z_q · exp(c). The factor c is a one-sided CUSUM, updated at the
  end of every hour: c ← max(0, c + λ(a − π)). Here a = 1 when the hour held a near alarm, an alarm whose excess stays
  inside the far-out fence Q3 + 3 IQR of the current peaks. π is the validation share of alarm hours, with Laplace's
  rule of succession, and λ = 0.1. This can only raise the threshold.
- **Triggers**, checked at the end of an hour once 24 hours are stored and at least a day has passed since the last
  refit, rejection or skip. A last day without alarms checks *too high*; otherwise *too low* is checked.
  - *Too low*: every hourly median of the last day is above that hour's threshold. Before the refit, far-out alarm hours
    are dropped: an hour whose peak excess is above the far-out fence of all alarm hours' excesses (with at least 4
    alarm hours), or whose median is above the far-out fence of the 24 hourly medians.
  - *Too high*: the last day had no alarm, its median is below the previous days in a 7-day memory, and the threshold
    sits above max(day max, P7) + 3 IQR(day). P7 is the highest daily peak of the 7 days within median + 3 × 1.4826 ×
    MAD (Hampel identifier, Leys et al., 2013).
- **Refit.** DSPOT is refitted on the last day alone. The refit is applied only if it moves the threshold in its
  trigger's direction (too low raises, too high lowers), and it resets c to 0. It is skipped below 10 peaks.

## Test-time adaptation

The settings are the same on every machine: without labels there is nothing to choose a per-machine setting on.

| Method | Setting | Source |
|---|---|---|
| M2N2 | SGD with Nesterov momentum 0.9, weight decay 1e-4, gradient clip 0.5, batch 256, one step per batch, γ = 0.99, η = 0.01, gated detrending | M2N2 as CANDI runs it (`protocol="candi"`); γ from M2N2 |
| CANDI | η = 0.03, 5 steps per update, α = 5, chi-square level 0.05, the "and" rule, buffer of 16 windows, gradient clip 0.5, initial gating 0 | CANDI; η is the median of the 15 per-machine values in its SMD scripts |
| CANDI on USAD | false-positive mining off: on USAD's latent the chi-square bound passes almost every window | this project |

- **M2N2** (Kim et al., 2024) updates every model parameter, using the positions the selection threshold passes. In
  gated detrending, the trend is updated only from those positions, so rejected anomalies move neither the trend nor
  the weights. Its code adapts only the MLP; the USAD extension uses USAD's per-position score as the loss.
- **CANDI** (Kim et al., 2026) keeps the backbone frozen and trains only the SANA side-networks. False-positive mining
  picks the windows it learns from.

The selection threshold is calibrated on the static model's validation scores but applied to the adapting model's
scores, which can drift in scale. This is a known limitation.

### Differences from the reference implementations

| Component | Reference | Here | Reason |
|---|---|---|---|
| PCA | PyOD standardises its input | no internal standardisation | the input is already standardised |
| Isolation Forest | TSB-AD z-scores each window | no per-window normalisation | the input is already standardised |
| USAD | window 5, 250 epochs, min-max scaler, L2 loss | window 10, 30 epochs, standard scaler, MSE, lowest-training-loss epoch | the same preprocessing for every model |
| POT | GPD by Grimshaw's method | SciPy MLE, at least 10 peaks | sign error at the γ = 0 candidate in the reference code |
| DSPOT | no rule for choosing d | d = 1440, at least 10 peaks | daily load cycle |
| M2N2 | M2N2's online loop; trend from every incoming point; MLP only | CANDI's M2N2 protocol; gated detrending; extended to USAD | see above |
| CANDI | gradient clip stated in the paper, not applied in the released code; η per machine; mining on | clip applied; η = 0.03 for all; mining off on USAD | see above |

## Evaluation

Every metric is computed on the test windows (stride 1, the "any" label), without point adjustment.

- **Per window:** precision, recall, F1-score (the tested metric), FPR, alarm rate, AUPRC and AUROC.
- **Per hour:** hours with a false alarm, per day.
- **Per segment:** F1-C, the harmonic mean of window precision and Recall PA, a modification of Garg et al.'s (2022)
  composite F-score. Event recall and detection delay are also reported.
- **Adaptation (S2, S4):** update ratio U/N, anomaly contamination U_a/N_a, the anomaly share of the update data U_a/U,
  and the normal share of the update data (U − U_a)/(N − N_a). M2N2 counts positions and CANDI counts windows.
- **R-DSPOT:** refits applied, rejected and skipped, by trigger direction.
- **Compute:** training, validation, inference, TTA, threshold-update and refit times.

Each configuration's performance is reported as the mean over the 28 machines. Comparisons are paired per machine, with
the sign of FPR and detection delay flipped so that a positive difference always favours the scenario. Each scenario is
tested on F1-score and on F1-C against its comparator with a two-sided Wilcoxon signed-rank test (SciPy's `wilcoxon`),
Holm-corrected within each group of 8 comparisons and each metric (α = 0.05). AUPRC is also tested where TTA is
involved (S2 against S1, S4 against S2). Machines with a zero or undefined difference leave the test, and each test's n
is reported. The other metrics are reported as median differences and the number of machines that improved, worsened
or stayed the same. The per-machine selection effect is estimated as Δ(S4, S2-POT) − Δ(S3, S1-POT), without a test.

**Shift analysis.** For each test day, the median score of the normal windows is compared against the 5th–95th
percentile band of the validation scores; a day keeping under half its windows once the anomalous ones are dropped is
skipped. A machine's score shifts when 3 or more consecutive days fall outside the band on PCA, the MLP or USAD
(Isolation Forest's score saturates and is not screened). Each machine falls into one of three groups: *score shift*;
*validation shift*, where the score does not shift but at least half of the validation days are already new against the
fit part; and *no shift*. The tested differences are split by group descriptively (`tools/shift_figures.py`,
`tools/feature_shift_figure.py`).

**Seed check.** S1 to S4 run again with seeds 2024 and 2025 on the five representative machines: 1-1, 1-3, 2-8 and 2-7,
one per kind of feature shift, and 3-4, the machine with the highest share of score-shifted test days. With the main
seed 2023 each cell has three runs. A machine's difference is stable when its sign is the same at all three seeds. PCA
is left out, since its fit draws no random numbers.

---

## Running

```powershell
.\.venv\Scripts\Activate.ps1
python run_all.py                                          # the thesis run, from the variables at the top of run_all.py
python run.py                                              # one preset, flags on the command line (uses configs/thesis.py)
python run.py --preset thesis --scenario s1,s3 --machine 3-4
python run.py --set train.epochs=1 --set threshold.pot_init_quantile=0.95
```

There are three presets. `thesis` is the setting above. `m2n2` is M2N2's own online setting. `candi` is the CANDI
paper's SMD setting, used to check the ports against its Tables 1, 2 and 7. Configuration is the typed
`ExperimentConfig` (`tsad/config.py`). `--set path=value` overrides any field by its dotted path, and an unknown path or
a bad value stops the run before it starts.

Results land in `runs/<run_group>/SMD/<machine>/<model>/`:

- one `metrics.csv` for every scenario;
- one flat folder per result, named `<scenario>[_<adapter>]_<threshold>` (`s1_q95`, `s2_m2n2_pot`, `s3_dspot`,
  `s4_candi_rdspot`);
- a `config_<adapter>.json` and a `run_log_<adapter>.txt` per run.

`tools/verify_saved_runs.py` recomputes every saved row from its arrays. `tools/thesis_tables.py` builds the result
tables, and `tools/threshold_figures.py` draws the threshold comparison figures.

## Repository layout

Two packages, one dependency rule: **`experiments/` imports `tsad/`, never the reverse.**

```
tsad/              library, knows nothing about the scenarios
  config.py          typed ExperimentConfig;  configs/  presets: thesis, m2n2, candi
  data/              load, scale, window
  detectors/         one file per detector, reached by name through registry.py
  adaptation/        M2N2 and CANDI
  thresholds/        q95, POT, oracle, DSPOT, R-DSPOT
  evaluation/        metrics
  analysis/          feature and score shift
  reporting/         figures, tables, comparisons across machines
experiments/       composition, the only place S1 to S4 exist (cells/, runner.py, sweep.py, cli.py)
run.py, run_all.py entry points
tools/             tables, figures, saved-run verification
```

## References

- Kim, D. et al. *When Model Meets New Normals: Test-Time Adaptation for Unsupervised Time-Series Anomaly Detection.*
  AAAI 2024. arXiv:2312.11976 (M2N2).
- Kim, H. et al. *CANDI: Curated Test-Time Adaptation for Multivariate Time-Series Anomaly Detection Under Distribution
  Shift.* arXiv:2604.01845.
- Siffer, A., Fouque, P.-A., Termier, A. & Largouët, C. *Anomaly Detection in Streams with Extreme Value Theory.*
  KDD 2017 (SPOT, DSPOT).
- Su, Y. et al. *Robust Anomaly Detection for Multivariate Time Series through Stochastic Recurrent Neural Network.*
  KDD 2019 (OmniAnomaly, SMD).
- Audibert, J. et al. *USAD: UnSupervised Anomaly Detection on Multivariate Time Series.* KDD 2020.
- Liu, F. T., Ting, K. M. & Zhou, Z.-H. *Isolation Forest.* ICDM 2008.
- Liu, Q. & Paparrizos, J. *The Elephant in the Room: Towards a Reliable Time-Series Anomaly Detection Benchmark.*
  NeurIPS 2024 (TSB-AD).
- Alves et al. *Revisiting OmniAnomaly for Anomaly Detection: Performance Metrics and Comparison with PCA-based Models.*
  arXiv:2603.18985.
- Garg, A. et al. *An Evaluation of Anomaly Detection and Diagnosis in Multivariate Time Series.* IEEE TNNLS 2022.
- Leys, C. et al. *Detecting outliers: Do not use standard deviation around the mean, use absolute deviation around the
  median.* JESP 2013.
