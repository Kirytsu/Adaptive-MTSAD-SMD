# Dynamic Thresholding with Test-Time Adaptation for Server Anomaly Detection

Research pipeline for unsupervised multivariate time-series anomaly detection on the Server Machine Dataset (SMD). It
evaluates the individual and combined contributions of test-time adaptation (TTA) and dynamic thresholding as a
controlled ablation study across four scenarios and four detectors. Training, threshold calibration, and test-time
adaptation use no labels; test labels are used solely for evaluation.

The study configuration is `tsad/configs/thesis.py`, the full batch entry point is `run_all.py`, and the consolidated
study outputs (seed 2023 across all 28 machines, seeds 2024–2025 on the 5 representative machines, gradient-clipping
ablation, summary tables, and final figures) live under `runs/thesis/`.

---

## Scenarios

Four scenarios cross two choices: a static detector (weights frozen after training) versus a detector updated online by
TTA during the test stream, and a static threshold (calibrated once on validation) versus a dynamic threshold (updated
during the test stream).

| Scenario | Models | TTA | Threshold | Comparator |
|---|---|---|---|---|
| S1 | PCA, Isolation Forest, MLP-AE, USAD | none | `q95`, `POT`, `Oracle F1-C`, `Oracle F1` | reference |
| S2 | MLP-AE, USAD | `M2N2`, `CANDI` | `q95`, `POT` (each selects its own adaptation data) | S1, same threshold |
| S3 | PCA, Isolation Forest, MLP-AE, USAD | none | `DSPOT`, `R-DSPOT` | S1 with `POT`; `R-DSPOT` also vs `DSPOT` (exploratory) |
| S4 | MLP-AE, USAD | `M2N2`, `CANDI` | `DSPOT`, `R-DSPOT` (alarms also select adaptation data) | S2 with `POT` (main), S3 same threshold (supporting) |

In S2, each static threshold runs an independent adaptation stream using its S1 threshold as the fixed selection gate
(`s2_gate_per_threshold`). In S4, a single dynamic threshold both raises alarms and gates adaptation data: a unit
passes into model adaptation when the threshold marks it normal. `DSPOT` and `R-DSPOT` are compared against `POT`
because all three are EVT-based thresholds sharing the same initial quantile (`95%`) and risk (`q = 0.01`). `Oracle F1-C`
and `Oracle F1` exist in S1 only as non-operational empirical ceilings.

## Data and preprocessing

- **SMD** (Su et al., 2019): 28 server machines, 38 telemetry features (CPU, memory, disk, swap, network, TCP/UDP),
  1-minute sampling, separate train and test halves with anomaly labels on the test half only. Each machine is modeled
  and evaluated independently.
- The train half is split chronologically into **fit** (80%) and **validation** (20%), following CANDI's split ratio.
  Fit trains the scaler and detector; validation is used solely for threshold calibration (and CANDI's FPM reference
  sets).
- NaN and infinite feature values are replaced with `0`. A `StandardScaler` fitted on fit is applied to fit,
  validation, and test; features that are constant on fit retain scale `1`.
- Sliding windows have length `L = 10` and stride `1`. A window is labeled anomalous if any of its 10 time steps is
  anomalous.
- PCA and Isolation Forest score the flattened window (`10 × 38 = 380` features). MLP-AE and USAD compute per-step MSE
  and aggregate the window anomaly score as the mean across all 10 time steps (`score_protocol="window_mean"`).

## Detectors

| Model | Setting | Source / rationale |
|---|---|---|
| PCA | Cumulative variance ≥ `0.25` (1–2 components of 380); PyOD score (Euclidean distance to unit eigenvectors divided by explained variance ratio; Shyu et al., 2003); TSB-AD/PyOD internal standardization, per-window z-scoring, and zero-pruning disabled | TSB-AD (Liu & Paparrizos, 2024) & PyOD (Zhao et al., 2019), without double standardization |
| Isolation Forest | `25` trees, `256` samples/tree, `80%` features/tree, per-window z-scoring disabled; negated `score_samples` so higher means more anomalous | `25` & `0.8` from TSB-AD; `256` from Liu et al. (2008) |
| MLP-AE | `380 → 190 → 95 → 128 → 95 → 190 → 380`, ReLU hidden layers, linear output; Adam `lr = 1e-3`, weight decay `1e-4`, batch `256`, 5-epoch linear warm-up then cosine decay, `30` epochs, MSE loss; checkpoint with lowest validation MSE checked every 5 epochs (`5, 10, …, 30`) | M2N2 architecture (Kim et al., 2024), CANDI training recipe (Kim et al., 2026) |
| USAD | Shared encoder `380 → 190 → 95 → 38` (ReLU), two symmetric decoders (ReLU hidden, sigmoid output); score weights `α = 0.1`, `β = 0.9`; two Adam `lr = 1e-3`, weight decay `1e-4`, flat lr, batch `256`, `30` epochs, MSE adversarial loss; lowest-training-loss checkpoint | Latent `38` from Audibert et al. (2020); `α, β` and epoch selection from M2N2 |

PCA and Isolation Forest have no gradient-based test-time adaptation and run in S1 and S3 only. An LSTM autoencoder
(`tsad/detectors/ae_lstm.py`) is also implemented in the library but excluded from the main thesis grid.

## Thresholds

All thresholds are calibrated on validation window scores. Dynamic thresholds start from that calibration and update
causally along the test stream.

| Threshold | Setting |
|---|---|
| `q95` | 95th percentile of validation scores (`α = 5` in CANDI) |
| `POT` | Initial level `u` at 95th percentile of validation scores, risk `q = 0.01`; GPD fitted via SciPy numerical MLE; falls back to 99th percentile if `< 10` peaks (Balkema & de Haan, 1974; Pickands III, 1975; Siffer et al., 2017) |
| `Oracle F1-C`, `Oracle F1` | Single static threshold on S1 test scores maximizing `F1-C` (`Best F1` in `metrics.csv`) or window `F1-score` on test labels; S1 empirical upper bounds only |
| `DSPOT` | `u` at 95th percentile of relative scores `x_t − M_t`, risk `q = 0.01`, drift depth `d = 1440` (one daily load cycle; Chen et al., 2008; Siffer et al., 2017); threshold remains at `u` if `< 10` peaks |
| `R-DSPOT` | Exploratory modification of `DSPOT` adding hourly one-sided CUSUM scaling and daily rule-based refits (`tsad/thresholds/rdspot.py`) |

**R-DSPOT (Recalibrated DSPOT)** retains DSPOT's per-step scoring and peak update while adding two recalibration
mechanisms designed for persistent upward or downward level shifts:

- **Hourly CUSUM scaling:** Within hour `j` (60 windows), the active threshold is `τ_t = M_t + z_q · exp(c_{j-1})`,
  updated causally at the end of each hour via `c_j = max(0, c_{j-1} + λ(a_j − π))` with `λ = 0.1` (adapted from
  quantile tracking, Angelopoulos et al., 2023; Page, 1954). Here `a_j ∈ {0, 1}` indicates whether hour `j` contained at
  least one *near alarm* (an alarm whose excess over `u` stays within the current peaks' far-out fence `Q3 + 3·IQR`;
  Tukey, 1977), and `π` is the validation share of alarm hours estimated with Laplace smoothing (Gelman et al., 2013).
- **Daily rule-based refit:** Checked at the end of each hour once 24 h of test data have elapsed and at least 24 h
  since the last refit attempt, paired with a 7-day weekly comparison memory initialized from validation (Gmach et al.,
  2007):
  - *Too low* (when the last 24 h contain alarms): triggers if all 24 hourly score medians exceed their respective
    pre-update hourly thresholds. Extreme alarm hours exceeding the far-out fence are filtered before refitting.
  - *Too high* (when the last 24 h are alarm-free): triggers if the 24 h score median is below the combined median of up
    to 7 preceding days and the post-CUSUM active threshold exceeds `max(max(D), P_7) + 3·IQR(D)`, where `D` is the last
    1,440 scores and `P_7` is the highest non-alarm daily peak over the last 7 days after outlier filtering with a
    Hampel identifier `median + 3 × 1.4826 × MAD` (Hampel, 1974; Leys et al., 2013).
- **Refit acceptance:** DSPOT is refitted on the retained last-day scores only; the refit is applied only if it moves
  the threshold in the trigger's direction (raising on *too low*, lowering on *too high*) and has at least 10 peaks,
  resetting `c_j = 0`.

## Test-time adaptation

Hyperparameters are fixed identically across all 28 machines because unsupervised deployment provides no labels for
per-machine tuning (Cygert et al., 2024).

| Method | Setting | Source / rationale |
|---|---|---|
| `M2N2` | SGD (Nesterov momentum `0.9`, weight decay `1e-4`), `η = 0.01`, gradient clip `0.5`, batch `256`, 1 step/batch, gated EMA detrending `γ_EMA = 0.99` | CANDI's M2N2 protocol (`protocol="candi"`) with median grid `η`; `γ_EMA` from Kim et al. (2024); extended to USAD |
| `CANDI` | SGD (Nesterov momentum `0.9`, weight decay `1e-4`, gradient clip `0.5`), `η = 0.03`, 5 steps per buffer (minimum `16` windows), FPM (`α = 5` top-5% hard set, Q1–Q3 moderate set, 5th-percentile chi-square gate, "and" rule), SANA (`Conv1d` kernel `3`, `d_model = 512`, `8` heads, `1` encoder layer, `d_ff = 512`, initial gating `0`) | Kim et al. (2026); `η = 0.03` is the median of CANDI's 15 per-machine SMD learning rates |
| `CANDI` on USAD | FPM disabled (chi-square bound on USAD's 38-dim latent passes nearly every window) | This study |

- **Gradient-clipping diagnostic ablation:** Removing the `0.5` gradient clip on Machine `2-8` (`MLP-AE`, `S4 CANDI
  DSPOT`) produces numerical divergence (`6,030` non-finite test scores from test window `17,665` onward, dropping
  AUPRC from `0.971` to `0.521`; stored in `runs/thesis/ablation_noclip/`).

### Intentional differences from reference implementations

| Component | Upstream reference | This pipeline | Reason |
|---|---|---|---|
| PCA | PyOD internal standardization | disabled | Input is already standardized on fit |
| Isolation Forest | TSB-AD per-window z-scoring | disabled | Input is already standardized on fit |
| USAD | window `5`, `250` epochs, min-max scaler, L2 loss | window `10`, `30` epochs, standard scaler, MSE loss, lowest-train-loss epoch | Uniform preprocessing and training budget across models |
| POT | Grimshaw root-finding MLE | SciPy numerical MLE, ≥ `10` peaks | Avoids sign bug at `γ = 0` candidate in reference code |
| DSPOT | No fixed rule for `d` | `d = 1440`, ≥ `10` peaks | One daily server workload cycle |
| M2N2 | Online loop; ungated detrending; MLP only | CANDI's batch protocol; gated detrending; extended to USAD | Prevents rejected anomalies from shifting EMA trend |
| CANDI | Clipping stated in paper but omitted in code; per-machine `η`; FPM always on | Clip `0.5` enforced; single `η = 0.03`; FPM off on USAD | Numerical stability and unsupervised single-setting protocol |

## Evaluation

All metrics are evaluated on test windows (`L = 10`, stride `1`, `"any"` label) without point-adjusted precision
inflation (Kim et al., 2022):

- **Window-level (no PA):** Precision, Recall, `F1-score` (tested), FPR, and `AUPRC` via trapezoidal rule (Davis &
  Goadrich, 2006; tested wherever TTA is involved).
- **Segment-level:** `F1-C` (tested), the harmonic mean of window precision and `Recall PA` (duration-weighted
  modification of composite F-score, Garg et al., 2022).
- **Operational burden & compute:** `FP hours/day` (full 60-window hours containing ≥ 1 false positive divided by test
  days), plus wall-clock training, inference, TTA, and threshold-update times via `perf_counter`. Note: 6 CANDI runs on
  seed 2023 (`1-5` USAD, `1-6` MLP/USAD, `1-7` MLP/USAD, `1-8` MLP) were re-timed cleanly without background load
  (zero metric change) and merged directly into `runs/thesis/seed2023/` `metrics.csv`.
- **Selection reliability (S2, S4):** Update ratio (`U / N`), anomaly pass-through (`U_a / N_a`), update contamination
  (`U_a / U`), normal pass-through (`(U − U_a) / (N − N_a)`), and stream anomaly share (`N_a / N`), measured per time
  step for M2N2 and per window for CANDI.
- **Statistical testing:** Paired two-sided Wilcoxon signed-rank test (Wilcoxon, 1945; Demšar, 2006) across the 28
  machines with Holm step-down correction (Holm, 1979) within each 8-comparison group at `α = 0.05`. Selection-gate
  interaction is estimated per machine via Difference-in-Differences `δ_m = (S4 − S2_POT)_m − (S3 − S1_POT)_m` (Angrist
  & Pischke, 2008).
- **Shift grouping:** Feature shift is screened via empirical energy distance (Székely & Rizzo, 2013) and score shift
  via ≥ 3 consecutive normal test days outside the validation 5th–95th percentile band on PCA, MLP-AE, or USAD, dividing
  the 28 SMD machines into *Score shift* (`15`), *Validation shift* (`5`), and *Normal* (`8`).
- **Seed sensitivity:** Re-run on seeds `2024` and `2025` (combined with seed `2023`) across the 5 representative
  machines (`1-1`, `1-3`, `2-7`, `2-8`, `3-4`) for non-PCA detectors (`96 / 110` paired comparisons sign-stable across
  all 3 seeds).

### Computing environment (saved study runs)

Intel Core i7-11370H (4 cores / 8 threads, 3.30 GHz), 15.7 GB RAM, NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB),
Windows 11, Python 3.13, PyTorch 2.6 (CUDA 12.4), scikit-learn 1.8, NumPy 2.4, SciPy 1.17, pandas 2.3.

---

## Running

```powershell
.\.venv\Scripts\Activate.ps1

# Full study grid (seed 2023 on all 28 machines + seeds 2024, 2025 on the 5 representative machines)
python run_all.py
python run_all.py --seed 2023 --arm candi                 # filter by seed and/or adapter arm

# Single preset run via CLI (defaults to tsad/configs/thesis.py)
python run.py --preset thesis --scenario s1,s3 --machine 3-4
python run.py --set train.epochs=1 --set threshold.pot_init_quantile=0.95

# Regenerate summary CSV tables from saved runs into runs/thesis/tables/
python tools/thesis_tables.py --run-group thesis --main-seed 2023

# Regenerate all 20 analysis figures into runs/thesis/figures/ (requires raw .npy/.npz run arrays & data/SMD)
python tools/thesis_figures.py --run-group thesis --seed 2023
python tools/thesis_figures.py --only seed_sensitivity,rdspot_decomposition

# Standalone shift and threshold figure tools
python tools/feature_shift_figure.py --machines 1-1,1-3,2-7,2-8 --out runs/thesis/figures/feature_shift_grid.png
python tools/shift_figures.py --run thesis/seed2023 --model mlp --out thesis/shift
python tools/threshold_figures.py --run-group thesis --seed 2023 --machine 1-1 --model isolation_forest
python tools/verify_saved_runs.py
```

Configuration is managed via typed dataclasses (`ExperimentConfig` in `tsad/config.py`) with presets in `tsad/configs/`
(`thesis`, `m2n2`, `candi`). `--set path=value` overrides any field by dotted path and rejects unknown keys.

> **Note on tracked run artifacts:** `runs/thesis/` commits all per-machine `metrics.csv`, `config_*.json`,
> `run_log_*.txt`, per-run and per-cell plots (`threshold_comparison.png`, `score_timeline.png`,
> `score_timeline_adapted.png`, `plot_ranking_curves.png`, `plot_feature_importance.png`),
> `shift/{index.csv,scores.csv}`, aggregated CSV tables (`runs/thesis/tables/`), and final 300-DPI analysis figures
> (`runs/thesis/figures/`). Large binary arrays (`.npy`, `.npz`), `feature_importance_*.csv`, and the raw `data/SMD/`
> dataset are gitignored; `tools/thesis_tables.py` works directly from the committed CSVs (skipping array-derived
> `Oracle F1` / `FP hours/day` if `.npy` files are absent, while their precomputed outputs are already committed in
> `runs/thesis/tables/`).

## Repository layout

Two packages with a strict one-way dependency rule: **`experiments/` imports `tsad/`, never the reverse.**

```text
tsad/                 core anomaly detection library (scenario-agnostic)
  config.py             typed ExperimentConfig; configs/ presets (thesis, m2n2, candi)
  data/                 SMD loader, chronological split, scaling, sliding windows
  detectors/            PCA, Isolation Forest, MLP-AE, USAD, LSTM-AE via registry.py
  adaptation/           M2N2 (gated detrending) and CANDI (FPM + SANA)
  thresholds/           q95, POT, Oracle, DSPOT, R-DSPOT
  evaluation/           window metrics, Recall PA, composite F1-C, AUPRC, alignment
  analysis/             energy-distance feature shift and score-shift screening
  reporting/            plotting primitives, statistical comparisons, console summaries
experiments/          S1-S4 scenario orchestration (cells/, runner.py, sweep.py, cli.py)
tools/                tables, figures, shift analysis, and saved-run verification
tests/                unit tests and upstream reference-parity checks
runs/thesis/          consolidated study results (seeds 2023-2025, ablation, shift, tables, figures)
run.py, run_all.py    CLI and full-grid entry points
```

Tests are plain Python scripts (`python tests/<test_file>.py`); tests verifying parity against upstream clones
automatically require local clones under `reference/` (gitignored).

---

## Technical references

- Angelopoulos, A. N., Candès, E. J., & Tibshirani, R. J. (2023). Conformal PID Control for Time Series Prediction.
  *Advances in Neural Information Processing Systems (NeurIPS 2023)*, 36.
  https://proceedings.neurips.cc/paper_files/paper/2023/hash/47f2fad8c1111d07f83c91be7870f8db-Abstract-Conference.html
- Angrist, J. D., & Pischke, J.-S. (2008). *Mostly Harmless Econometrics: An Empiricist's Companion*. Princeton
  University Press.
- Audibert, J., Michiardi, P., Guyard, F., Marti, S., & Zuluaga, M. A. (2020). USAD: UnSupervised Anomaly Detection on
  Multivariate Time Series. *Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data
  Mining (KDD '20)*, 3395–3404. https://doi.org/10.1145/3394486.3403392
- Balkema, A. A., & de Haan, L. (1974). Residual Life Time at Great Age. *The Annals of Probability*, 2(5), 792–804.
  https://doi.org/10.1214/aop/1176996548
- Chen, G., He, W., Liu, J., Nath, S., Rigas, L., Xiao, L., & Zhao, F. (2008). Energy-Aware Server Provisioning and
  Load Dispatching for Connection-Intensive Internet Services. *Proceedings of the 5th USENIX Symposium on Networked
  Systems Design and Implementation (NSDI '08)*, 337–350.
- Cygert, S., Sójka, D., Trzciński, T., & Twardowski, B. (2024). Realistic Evaluation of Test-Time Adaptation
  Algorithms: Unsupervised Hyperparameter Selection. https://doi.org/10.48550/arXiv.2407.14231
- Davis, J., & Goadrich, M. (2006). The Relationship between Precision-Recall and ROC Curves. *Proceedings of the 23rd
  International Conference on Machine Learning (ICML '06)*, 233–240. https://doi.org/10.1145/1143844.1143874
- Demšar, J. (2006). Statistical Comparisons of Classifiers over Multiple Data Sets. *Journal of Machine Learning
  Research*, 7, 1–30. https://jmlr.org/papers/v7/demsar06a.html
- Garg, A., Zhang, W., Samaran, J., Savitha, R., & Foo, C.-S. (2022). An Evaluation of Anomaly Detection and Diagnosis
  in Multivariate Time Series. *IEEE Transactions on Neural Networks and Learning Systems*, 33(6), 2508–2517.
  https://doi.org/10.1109/TNNLS.2021.3105827
- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013). *Bayesian Data Analysis*
  (3rd ed.). Chapman and Hall/CRC. https://doi.org/10.1201/b16018
- Gmach, D., Rolia, J., Cherkasova, L., & Kemper, A. (2007). Workload Analysis and Demand Prediction of Enterprise Data
  Center Applications. *2007 IEEE 10th International Symposium on Workload Characterization (IISWC)*, 171–180.
- Hampel, F. R. (1974). The Influence Curve and Its Role in Robust Estimation. *Journal of the American Statistical
  Association*, 69(346), 383–393. https://doi.org/10.1080/01621459.1974.10482962
- Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics*, 6(2),
  65–70.
- Kim, D., Park, S., & Choo, J. (2024). When Model Meets New Normals: Test-Time Adaptation for Unsupervised Time-Series
  Anomaly Detection. *Proceedings of the AAAI Conference on Artificial Intelligence*, 38(12), 13113–13121.
  https://doi.org/10.1609/aaai.v38i12.29210
- Kim, H., Mok, J., Lee, H., Shin, J., & Yoon, S. (2026). CANDI: Curated Test-Time Adaptation for Multivariate
  Time-Series Anomaly Detection Under Distribution Shift. *Proceedings of the AAAI Conference on Artificial
  Intelligence*, 40(17), 15018–15026. https://doi.org/10.1609/aaai.v40i17.38524
- Kim, S., Choi, K., Choi, H.-S., Lee, B., & Yoon, S. (2022). Towards a Rigorous Evaluation of Time-Series Anomaly
  Detection. *Proceedings of the AAAI Conference on Artificial Intelligence*, 36(7), 7194–7201.
  https://doi.org/10.1609/aaai.v36i7.20680
- Leys, C., Ley, C., Klein, O., Bernard, P., & Licata, L. (2013). Detecting Outliers: Do Not Use Standard Deviation Around
  the Mean, Use Absolute Deviation Around the Median. *Journal of Experimental Social Psychology*, 49(4), 764–766.
  https://doi.org/10.1016/j.jesp.2013.03.013
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. *2008 Eighth IEEE International Conference on Data
  Mining (ICDM)*, 413–422. https://doi.org/10.1109/ICDM.2008.17
- Liu, Q., & Paparrizos, J. (2024). The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection
  Benchmark. *Advances in Neural Information Processing Systems (NeurIPS 2024), Datasets and Benchmarks Track*, 37.
  https://proceedings.neurips.cc/paper_files/paper/2024/hash/c3f3c690b7a99fba16d0efd35cb83b2c-Abstract-Datasets_and_Benchmarks_Track.html
- Page, E. S. (1954). Continuous Inspection Schemes. *Biometrika*, 41(1–2), 100–115.
  https://doi.org/10.1093/biomet/41.1-2.100
- Pickands III, J. (1975). Statistical Inference Using Extreme Order Statistics. *The Annals of Statistics*, 3(1),
  119–131. https://doi.org/10.1214/aos/1176343003
- Shyu, M.-L., Chen, S.-C., Sarinnapakorn, K., & Chang, L. (2003). A Novel Anomaly Detection Scheme Based on Principal
  Component Classifier. *Proceedings of the IEEE Foundations and New Directions of Data Mining Workshop (ICDM '03)*,
  172–179.
- Siffer, A., Fouque, P.-A., Termier, A., & Largouët, C. (2017). Anomaly Detection in Streams with Extreme Value
  Theory. *Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining
  (KDD '17)*, 1067–1075. https://doi.org/10.1145/3097983.3098144
- Su, Y., Zhao, Y., Niu, C., Liu, R., Sun, W., & Pei, D. (2019). Robust Anomaly Detection for Multivariate Time Series
  through Stochastic Recurrent Neural Network. *Proceedings of the 25th ACM SIGKDD International Conference on
  Knowledge Discovery & Data Mining (KDD '19)*, 2828–2837. https://doi.org/10.1145/3292500.3330672
- Székely, G. J., & Rizzo, M. L. (2013). Energy Statistics: A Class of Statistics Based on Distances. *Journal of
  Statistical Planning and Inference*, 143(8), 1249–1272. https://doi.org/10.1016/j.jspi.2013.03.018
- Tukey, J. W. (1977). *Exploratory Data Analysis*. Addison-Wesley.
- Wilcoxon, F. (1945). Individual Comparisons by Ranking Methods. *Biometrics Bulletin*, 1(6), 80–83.
- Zhao, Y., Nasrullah, Z., & Li, Z. (2019). PyOD: A Python Toolbox for Scalable Outlier Detection. *Journal of Machine
  Learning Research*, 20(96), 1–7. https://jmlr.org/papers/v20/19-011.html
