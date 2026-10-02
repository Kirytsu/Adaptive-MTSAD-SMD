"""
ExperimentPipeline — top-level orchestrator.

Consumes an `ExperimentConfig` (see `tsad/config.py`) and runs:
    load → preprocess → fit → score → cells → evaluate → save.

This module composes the `tsad` library; the library never imports from here.
"""
from __future__ import annotations

import sys
import time
from typing import Iterable

import numpy as np
import pandas as pd

from tsad.adaptation import TTACalibration, TTAManager
from tsad.config import ExperimentConfig
from tsad.data import load_asd_machine, load_smd_machine
from tsad.evaluation import Evaluator, ScoreProcessor, cap_scores
from tsad.thresholds import build_policy
from tsad.thresholds.base import quantile_name, quantile_threshold
from tsad.data import Preprocessor, expand_windows
from tsad.detectors.base import ScoreResolution
from tsad.detectors.registry import build_detector, detector_input, resolve
from tsad.utils import Logger

from experiments.cells.result import CellResult, Scenario
from experiments.cells.s1_offline import run_s1_offline
from experiments.cells.streaming import run_streaming
from experiments.artifacts import ArtifactWriter
from experiments.results import ResultCollector
from experiments.run_folder import RunFolder
from experiments.seeding import seed_everything


class ExperimentPipeline:
    def __init__(self, cfg: ExperimentConfig, dataset: str, machine: str):
        self.cfg = cfg
        self.dataset = dataset
        self.machine = machine
        self.folder: RunFolder | None = None
        self.collector: ResultCollector | None = None
        self.artifacts: ArtifactWriter | None = None
        self.data_pack: dict | None = None
        self.executors: list = []
        # Per-model train/val/test scores, keyed by model name: a detector returns what it
        # computed (`score()` -> `ScoreResult`) and never carries a run's scores as one of
        # its own mutable fields.
        self.scores: dict = {}
        self.preprocessor: Preprocessor | None = None
        self.evaluator: Evaluator | None = None
        self.tta_manager: TTAManager | None = None
        # Per adaptive model name: what its TTA strategy calibrates on, built while scoring.
        self.calibration: dict[str, TTACalibration] = {}
        self.score_processor: ScoreProcessor | None = None
        # Timing the runner measures per model name and hands to the cells: fit time, and
        # the time to score the test windows offline (S1's inference time).
        self.train_s: dict = {}
        self.infer_ms: dict = {}

    def run(self, model_names: list, scenarios: list) -> pd.DataFrame:
        # Seeded per experiment, not once per process: `run.py` runs many experiments in
        # one process, and each must start from the same RNG state as if it ran alone.
        seed_everything(self.cfg.train.seed)
        self.folder = RunFolder(self.dataset, self.machine, model_names, self.cfg)
        self.collector = ResultCollector(self.dataset, self.machine, self.folder.metrics_file)
        self.artifacts = ArtifactWriter(self.folder, self.machine, self.cfg)
        print(f"  [TTA] Initializing with method: "
              f"{self.cfg.tta.method.upper() if self.cfg.tta.enabled else 'OFF'}")
        self.preprocessor = Preprocessor(self.cfg.preprocess)
        self.evaluator = Evaluator(self.cfg.threshold.target_fpr)
        self.score_processor = ScoreProcessor(norm_type=self.cfg.threshold.score_norm)

        original_stdout = sys.stdout
        try:
            sys.stdout = Logger(self.folder.log_file)

            print("=" * 60)
            print(f"EXPERIMENT: {self.dataset} | Machine: {self.machine}")
            print(f"Run Path  : {self.folder.path}")
            print("=" * 60)

            print("\n[1/5] Loading data...")
            raw_data = self._load_raw_data()

            print("[2/5] Preprocessing data...")
            self.data_pack = self.preprocessor.process(raw_data)

            print(f"[3/5] Fitting models: {model_names}...")
            executors = self._build_executors(model_names)
            self._fit_executors(executors, self.data_pack)
            self.executors = executors

            print("[4/5] Scoring train/test windows...")
            self._score_executors(executors, self.data_pack)
            # No-op when `tta.enabled` is False; it still exists so cells dispatch uniformly.
            self.tta_manager = TTAManager(
                self.cfg.tta, self.cfg.candi, self.data_pack["meta"]["window"],
                self.calibration,
            )

            print(f"[5/5] Running scenarios: {scenarios}...")
            for scenario in scenarios:
                results = self._run_scenario(scenario, executors, self.data_pack)
                self._evaluate_results(
                    results, self.cfg.threshold.static, self.data_pack["y_test_point"]
                )

            print("Finalizing & saving results...")
            df = self.collector.save()
            print(f"Metrics saved to: {self.folder.metrics_file}")
            return df
        finally:
            sys.stdout = original_stdout

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------
    def _load_raw_data(self) -> dict:
        if self.dataset == "SMD":
            return load_smd_machine(self.machine)
        return load_asd_machine(self.machine)

    def _build_executors(self, model_names: list):
        pack_meta = self.data_pack["meta"]
        n_feat = pack_meta["n_feat"]
        window = pack_meta["window"]

        keys = []
        for name in model_names:
            key = resolve(name)
            if key not in keys:
                keys.append(key)

        executors = [
            build_detector(key, self.cfg.models[key].params, self.cfg.train, self.cfg.tta,
                           n_feat, window)
            for key in keys
        ]
        if not executors:
            raise ValueError(f"No supported models requested: {model_names}")
        return executors

    # ------------------------------------------------------------------
    # Fit + score
    # ------------------------------------------------------------------
    def _fit_executors(self, executors, pack: dict):
        for executor in executors:
            x_train = detector_input(executor, pack, "train")
            print(f"  - Fitting {executor.model_name} on {x_train.shape}")
            t0 = time.perf_counter()
            executor.fit(x_train)
            self.train_s[executor.model_name] = time.perf_counter() - t0
            # Anything a detector must learn from data it was not fitted on — LSTM-AE's
            # Mahalanobis statistics, CANDI's reference sets — comes from here.
            executor.calibrate(detector_input(executor, pack, "val"))
            executor.snapshot()

    def _score_executors(self, executors, pack: dict):
        """Scores each executor once and stores the result in `self.scores`, keyed by model
        name — a detector returns what it computed and never carries a run's scores as one
        of its own fields (ticket 08)."""
        for executor in executors:
            x_train = detector_input(executor, pack, "train")
            x_val = detector_input(executor, pack, "val")
            x_test = detector_input(executor, pack, "test")

            train_score, train_dim = executor.score(x_train)
            # Held out from fitting: this is what a threshold policy calibrates on.
            val_score, _ = executor.score(x_val)
            t0 = time.perf_counter()
            test_score, test_dim = executor.score(x_test)
            self.infer_ms[executor.model_name] = (time.perf_counter() - t0) * 1000

            scores = {
                "train": self._as_flat_score(train_score),
                "dim_train": self._as_flat_dim(train_dim),
                "val": self._as_flat_score(val_score),
                "test": self._as_flat_score(test_score),
                "dim_test": self._as_flat_dim(test_dim),
            }
            self.scores[executor.model_name] = scores
            self._prepare_gate(executor, x_val, scores["val"])

            print(
                f"  - [{executor.model_name}] "
                f"train_windows={len(scores['train'])} "
                f"val_windows={len(scores['val'])} "
                f"test_windows={len(scores['test'])}"
            )

    def _prepare_gate(self, executor, x_val: np.ndarray, val_score: np.ndarray) -> None:
        """Hand an adaptive detector's strategy what it calibrates on, including the frozen
        threshold its gate needs.

        M2N2 gates per timestep, so the gate threshold is calibrated on per-timestep
        validation scores — the same quantity the stream will produce — rather than on the
        window means the reported thresholds use.
        """
        if not getattr(executor, "is_adaptive", False):
            return
        point_scores = cap_scores(
            np.asarray(val_score).reshape(-1)
            if executor.score_resolution == ScoreResolution.TIMESTEP
            else executor.point_scores(x_val).reshape(-1)
        )
        policy = build_policy("quantile", self.cfg.threshold)
        gate_tau = policy.calibrate(point_scores)
        # CANDI builds its reference sets from the windows; M2N2 needs only the scores.
        self.calibration[executor.model_name] = TTACalibration(
            point_scores=point_scores, windows=x_val,
            scores=self.scores[executor.model_name]["val"], gate_tau=gate_tau,
        )
        print(f"  - [{executor.model_name}] gate tau={gate_tau:.6f} "
              f"(per-timestep, from {len(point_scores)} validation points)")

    @staticmethod
    def _as_flat_score(scores: np.ndarray) -> np.ndarray:
        scores = cap_scores(np.asarray(scores, dtype=np.float32))
        if scores.ndim == 2:
            return scores.reshape(-1)
        return scores

    @staticmethod
    def _as_flat_dim(dims):
        if dims is None:
            return None
        dims = np.asarray(dims, dtype=np.float32)
        if dims.ndim == 3:                   # (N, W, D) -> (N*W, D)
            return dims.reshape(-1, dims.shape[-1])
        return dims

    @staticmethod
    def _filter_dl_models(executors):
        dl = [e for e in executors if getattr(e, "is_adaptive", False)]
        skipped = [e.model_name for e in executors if not getattr(e, "is_adaptive", False)]
        if skipped:
            print(f"  [FILTER] Skipping non-DL models for TTA scenario: {skipped}")
        return dl

    @staticmethod
    def _filter_streaming_compatible(executors):
        """S3 iterates by window (`n_windows = len(y_test)`); a `raw_native` detector
        (Alves's model-free floors) reports one score per timestep over the whole,
        unwindowed series instead — slicing it by window index would only ever touch a
        small, wrong prefix of it. Skip rather than silently misalign."""
        streamable = [e for e in executors if e.score_resolution != ScoreResolution.RAW_NATIVE]
        skipped = [e.model_name for e in executors
                   if e.score_resolution == ScoreResolution.RAW_NATIVE]
        if skipped:
            print(f"  [FILTER] Skipping unwindowed models for a streaming scenario: {skipped}")
        return streamable

    # ------------------------------------------------------------------
    # Scenarios
    # ------------------------------------------------------------------
    def _run_scenario(self, scenario: str, executors, pack: dict) -> list[CellResult]:
        cell = Scenario.parse(scenario)

        # Every cell starts from the fitted model, never from another cell's adaptation.
        for executor in executors:
            executor.restore()
        self.tta_manager.reset()

        if cell is Scenario.S1:
            return run_s1_offline(executors, self.scores, self.train_s, self.infer_ms)

        if cell.adapts and not self.cfg.tta.enabled:
            print(f"  [{cell.name}] tta.enabled is False — skipping, the cell adapts.")
            return []

        if cell is Scenario.S2:
            dl = self._filter_dl_models(executors)
            if not dl:
                print("  [S2] No DL models available — skipping S2.")
                return []
            return run_streaming(
                dl, pack, self.scores, self.train_s,
                batch_size=self.cfg.tta.batch_size,
                tta_manager=self.tta_manager,
            )

        if cell is Scenario.S3:
            streamable = self._filter_streaming_compatible(executors)
            if not streamable:
                print("  [S3] No streaming-compatible models available — skipping S3.")
                return []
            results = []
            for dm in self.cfg.threshold.dynamic:
                print(f"  [S3] Running dynamic thresholding with method: {dm.upper()} (no TTA)")
                results.extend(run_streaming(
                    streamable, pack, self.scores, self.train_s,
                    batch_size=self.cfg.tta.batch_size,
                    policies=self._streaming_policies(dm, streamable),
                ))
            return results

        if cell in (Scenario.S4_PRED, Scenario.S4_GATE):
            # `2026-09-21-claim-is-the-threshold-by-adaptation-grid`: S4 is two cells, not
            # one — bare "s4" would leave the run not saying which gate it used.
            gate = "frozen" if cell is Scenario.S4_PRED else "dynamic"
            dl = self._filter_dl_models(executors)
            if not dl:
                print(f"  [S4-{gate.upper()}] No DL models available — skipping S4.")
                return []
            results = []
            for dm in self.cfg.threshold.dynamic:
                print(f"  [S4-{'PRED' if gate == 'frozen' else 'GATE'}] "
                      f"TTA + Dynamic threshold ({dm.upper()})")
                results.extend(run_streaming(
                    dl, pack, self.scores, self.train_s,
                    batch_size=self.cfg.tta.batch_size,
                    tta_manager=self.tta_manager,
                    policies=self._streaming_policies(dm, dl),
                    gate=gate,
                ))
            return results

        raise AssertionError(f"unhandled scenario {cell}")

    def _streaming_policies(self, method: str, executors) -> dict:
        """One calibrated policy per model, for a scenario that thresholds as it streams.

        A streaming cell sees the detector's raw scores, so the policy calibrates on the
        raw validation scores too. Anything that would make raw and processed scores
        differ — a detector scoring the other way round, or score normalisation — would
        put the two on different scales, so it is refused rather than silently mixed.
        """
        if self.cfg.threshold.score_norm is not None:
            raise ValueError(
                "Streaming thresholds run on raw scores; score_norm="
                f"{self.cfg.threshold.score_norm!r} would scale only the reported ones."
            )
        policies = {}
        for executor in executors:
            if executor.score_direction != "higher_is_worse":
                raise ValueError(
                    f"{executor.model_name} scores {executor.score_direction}; a streaming "
                    "threshold needs scores already oriented higher-is-worse."
                )
            policy = build_policy(method, self.cfg.threshold)
            if not policy.streaming:
                raise ValueError(f"{method!r} is a static policy; S3/S4 need a streaming one.")
            policy.calibrate(self.scores[executor.model_name]["val"])
            policies[executor.model_name] = policy
        return policies

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def _to_points(self, per_window: np.ndarray) -> np.ndarray:
        """One value per window becomes one per timestep, so every number is reported at
        the resolution of the series rather than of the windowing."""
        meta = self.data_pack["meta"]
        return expand_windows(per_window, meta["window"], meta["stride"])

    def _points_for(self, executor, values: np.ndarray) -> np.ndarray:
        """Per-timestep values from whatever resolution this detector scores at.

        A deep detector already reports one score per timestep, which is the resolution
        M2N2 reports at; a classical one scores whole windows, and its single decision
        covers every timestep beneath it. `window_native` (CANDI's own protocol) and
        `raw_native` (Alves's unwindowed floors) score one value per window/timestep too,
        but are never expanded: each is evaluated directly against its own label array, at
        whatever stride it was produced at (`_evaluate_results`).
        """
        if executor.score_resolution.is_native:   # never expanded
            return np.asarray(values)
        return self._to_points(values)

    def _record(self, result: CellResult, y_true, prediction, score_points, dim_points,
                threshold_value: float, threshold_method: str, threshold_type: str,
                audit: bool = True) -> dict:
        """Print the diagnostics, build the row, and hand it to the collector. Returns the stored row."""
        _print_diagnostics(result.model_name, y_true, prediction, score_points,
                           threshold_value, audit)
        row = self.evaluator.evaluate(
            result.model_name, y_true, prediction, score_points,
            threshold_value=threshold_value,
            scenario=result.label,
            threshold_method=threshold_method,
            threshold_type=threshold_type,
            anomaly_score_dim=dim_points,
            train_mu=self.score_processor.mu,
            train_std=self.score_processor.std,
            train_s=result.train_s,
            update_s=result.update_s,
            infer_ms=result.infer_ms,
            tta_contamination=result.tta_contamination,
            update_ratio=result.update_ratio,
            seed=self.cfg.train.seed,
        )
        return self.collector.add(row)

    def _evaluate_results(self, scenario_results: list[CellResult], threshold_methods: list, y_point: np.ndarray):
        for result in scenario_results:
            s_test_raw = self._as_flat_score(result.anomaly_score_test)
            train_raw = self._as_flat_score(result.anomaly_score_train)

            executor = next(
                (e for e in self.executors if e.model_name == result.model_name),
                None,
            )
            if executor is None:
                raise RuntimeError(f"No executor named {result.model_name!r} to evaluate.")

            window = self.data_pack["meta"]["window"]
            # `window_native` is CANDI's own evaluation unit (`reference/CANDI/predictor.py`:
            # one score, one "any"-policy label, per window) — valid at any stride, so it
            # never routes through the point-level `y_point` the tiled protocols need.
            # `raw_native` (Alves's unwindowed floors) is the same idea one level finer:
            # one score, one label, per raw timestep, read straight off `y_test_raw`.
            native = executor.score_resolution.is_native
            if executor.score_resolution == ScoreResolution.WINDOW_NATIVE:
                y_used = self.data_pack["y_test"]
            elif executor.score_resolution == ScoreResolution.RAW_NATIVE:
                y_used = self.data_pack["y_test_raw"]
            else:
                y_used = y_point
            expected = len(y_used) if native else len(y_used) // window
            if len(s_test_raw) != expected:
                raise RuntimeError(
                    f"{result.model_name}: {len(s_test_raw)} scores for {expected} "
                    f"expected at {executor.score_resolution} resolution — the two are "
                    "not the same stream."
                )

            # Raw scores are what a streaming threshold consumes and the model does not
            # depend on the threshold, so keep them: a threshold sweep then never needs
            # the model rerun.
            if result.scenario.saves_raw_scores:
                self.artifacts.save_raw_scores(
                    result.scenario.value, result.model_name,
                    val=np.asarray(self.scores[result.model_name]["val"]),
                    test=s_test_raw,
                    label=y_used,
                    resolution=executor.score_resolution.value,
                )

            direction = getattr(executor, "score_direction", "higher_is_worse")
            # Both calls normalise against the same training statistics, so mu/std on the
            # processor stay the training ones whichever split is being oriented.
            _, s_val = self.score_processor.process(
                train_raw, self.scores[executor.model_name]["val"], direction=direction
            )
            s_train, s_test = self.score_processor.process(
                train_raw, s_test_raw, direction=direction
            )

            score_points = self._points_for(executor, s_test)
            # For the timeline: the oriented train scores, one per stride_train step. A
            # timestep detector scores every position of every window, so the last column
            # is the one score per window end that lines up with the test axis.
            train_trace = s_train
            if executor.score_resolution == ScoreResolution.TIMESTEP and len(s_train) % window == 0:
                train_trace = s_train.reshape(-1, window)[:, -1]
            # Per-feature scores are one row per window; the masks they are indexed by
            # are per timestep, so they tile the same way the scores do. `window_native`
            # and `raw_native` scores are already one row per window/timestep and stay
            # that way; a plain "timestep" detector's *main* score needs no expansion but
            # its per-feature `dim` scores are still one row per window, so they still do.
            already_native_dims = executor.score_resolution in (
                ScoreResolution.WINDOW_NATIVE, ScoreResolution.RAW_NATIVE)
            dim_points = result.anomaly_score_dim
            if not already_native_dims and dim_points is not None and len(dim_points) == len(y_used) // window:
                dim_points = self._to_points(dim_points)

            q_name = quantile_name(self.cfg.threshold.target_fpr)
            q_value = quantile_threshold(s_train, self.cfg.threshold.target_fpr, method="linear")
            gating_ratio = float(np.mean(s_test < q_value))
            print(f"  [{result.model_name}] Gating Ratio: {gating_ratio:.2%} (Threshold {q_name}: {q_value:.6f})")

            # S3/S4 carry inline predictions
            if result.scenario.streams_threshold:
                threshold_trace = result.threshold_trace
                th_value = float(np.mean(threshold_trace)) if threshold_trace is not None else 0.0
                prediction = self._points_for(executor, result.prediction_dyn).astype(np.int32)

                row = self._record(
                    result, y_used, prediction, score_points, dim_points,
                    threshold_value=th_value, threshold_method="dynamic",
                    threshold_type="Adaptive",
                    audit=False,   # the threshold moved; one value cannot explain it
                )
                self.artifacts.save(
                    result.model_name, result.label.lower(), "dynamic",
                    row["Threshold_Value"], y_used, prediction, score_points,
                    dim_score=dim_points,
                    anomaly_score_train=train_trace,
                    threshold_trace=self._points_for(executor, threshold_trace)
                    if threshold_trace is not None else None,
                )
                continue

            # S1/S2 — static thresholds, calibrated on the held-out validation split.
            for threshold_method in threshold_methods:
                policy = build_policy(threshold_method, self.cfg.threshold)
                is_oracle = policy.supervised
                th_type = "Oracle" if is_oracle else "Unsupervised"
                threshold_value = policy.calibrate(
                    s_val, test_scores=score_points, test_labels=y_used
                )
                raw_prediction, _ = policy.predict(s_test)
                prediction = self._points_for(executor, raw_prediction)
                print(f"    [{policy.name}] th={threshold_value:.4f} "
                      f"| anomaly rate {float(np.mean(prediction)):.2%}")

                row = self._record(
                    result, y_used, prediction, score_points, dim_points,
                    threshold_value=threshold_value, threshold_method=policy.name,
                    threshold_type=th_type,
                )
                self.artifacts.save(
                    result.model_name, result.label.lower(), policy.name,
                    row["Threshold_Value"], y_used, prediction, score_points,
                    dim_score=dim_points,
                    anomaly_score_train=train_trace,
                )


def _print_diagnostics(model_name, y_true, prediction, anomaly_score,
                       threshold_value: float, audit: bool) -> None:
    """The two one-line checks printed beside each row. `audit` is False for a streaming
    policy: its threshold moves, so a single reported value cannot reproduce its decisions
    and the check would only ever fire."""
    if np.any(y_true == 1):
        # Printed diagnostic only; nothing downstream reads these percentiles.
        norm_q = np.percentile(anomaly_score[y_true == 0], [90, 99])
        anom_q = np.percentile(anomaly_score[y_true == 1], [10, 50])
        print(f"    [DIST] Normal q90={norm_q[0]:.2f}, q99={norm_q[1]:.2f} "
              f"| Anom q10={anom_q[0]:.2f}, q50={anom_q[1]:.2f}")
    if audit:
        raw_pred = (anomaly_score >= threshold_value).astype(int)
        mismatch = int(np.sum(raw_pred != prediction))
        if mismatch:
            print(f"  [DIAG][{model_name}] Prediction Mismatch: {mismatch} points "
                  f"({mismatch / len(prediction):.2%}) — the reported threshold does not "
                  f"reproduce the reported decisions.")


def run_experiment(
    cfg: ExperimentConfig,
    machine: str | None = None,
    model_names: Iterable[str] | None = None,
    scenarios: Iterable[str] | None = None,
) -> pd.DataFrame:
    """
    Run the pipeline for a single machine.

    `machine` / `model_names` / `scenarios` default to values from `cfg` but
    can be overridden (e.g. by CLI flags in `run.py`).
    """
    machine = machine or cfg.data.machines[0]
    if model_names is None:
        model_names = [name for name, mc in cfg.models.items() if mc.enabled]
    else:
        model_names = list(model_names)
    scenarios = list(scenarios) if scenarios is not None else list(cfg.scenarios)

    pipeline = ExperimentPipeline(cfg, cfg.data.dataset, machine)
    return pipeline.run(model_names=model_names, scenarios=scenarios)
