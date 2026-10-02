"""
ExperimentPipeline — top-level orchestrator.

Consumes an `ExperimentConfig` (see `tsad/config.py`) and runs:
    load → preprocess → fit → score → cells → evaluate → save.

This module composes the `tsad` library; the library never imports from here.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from tsad.adaptation import TTACalibration, TTAManager
from tsad.config import ExperimentConfig
from tsad.data import Preprocessor, load_asd_machine, load_smd_machine
from tsad.detectors.base import ScoreResolution
from tsad.evaluation import Evaluator, PointAlignment, ScoreProcessor, flatten_scores
from tsad.thresholds import build_policy
from tsad.thresholds.base import quantile_name, quantile_threshold
from tsad.utils import Logger

from experiments.cells.result import CellResult, Scenario
from experiments.cells.s1_offline import run_s1_offline
from experiments.cells.streaming import run_streaming
from experiments.artifacts import ArtifactWriter
from experiments.fitting import build_executors, fit_executors, score_executors
from experiments.policies import streaming_policies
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
        # The data views per split (`x_train_seq`, `y_test`, ...) plus `meta`.
        self.views: dict | None = None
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
            self.views = self.preprocessor.process(raw_data)

            print(f"[3/5] Fitting models: {model_names}...")
            executors = build_executors(self.cfg, model_names, self.views["meta"])
            self.train_s = fit_executors(executors, self.views)
            self.executors = executors

            print("[4/5] Scoring train/test windows...")
            self.scores, self.infer_ms, self.calibration = score_executors(
                executors, self.views, self.cfg)
            # No-op when `tta.enabled` is False; it still exists so cells dispatch uniformly.
            self.tta_manager = TTAManager(
                self.cfg.tta, self.cfg.candi, self.views["meta"]["window"],
                self.calibration,
            )

            print(f"[5/5] Running scenarios: {scenarios}...")
            for scenario_name in scenarios:
                results = self._run_scenario(scenario_name, executors)
                self._evaluate_results(results, self.cfg.threshold.static)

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

    @staticmethod
    def _adaptive_only(executors):
        adaptive = [e for e in executors if getattr(e, "is_adaptive", False)]
        skipped = [e.model_name for e in executors if not getattr(e, "is_adaptive", False)]
        if skipped:
            print(f"  [FILTER] Skipping non-DL models for TTA scenario: {skipped}")
        return adaptive

    @staticmethod
    def _streamable_only(executors):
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
    def _run_scenario(self, scenario_name: str, executors) -> list[CellResult]:
        scenario = Scenario.parse(scenario_name)
        views = self.views

        # Every cell starts from the fitted model, never from another cell's adaptation.
        for executor in executors:
            executor.restore()
        self.tta_manager.reset()

        if scenario is Scenario.S1:
            return run_s1_offline(executors, self.scores, self.train_s, self.infer_ms)

        if scenario.adapts and not self.cfg.tta.enabled:
            print(f"  [{scenario.name}] tta.enabled is False — skipping, the cell adapts.")
            return []

        if scenario is Scenario.S2:
            adaptive = self._adaptive_only(executors)
            if not adaptive:
                print("  [S2] No DL models available — skipping S2.")
                return []
            return run_streaming(
                adaptive, views, self.scores, self.train_s,
                batch_size=self.cfg.tta.batch_size,
                tta_manager=self.tta_manager,
            )

        if scenario is Scenario.S3:
            streamable = self._streamable_only(executors)
            if not streamable:
                print("  [S3] No streaming-compatible models available — skipping S3.")
                return []
            results = []
            for dynamic_method in self.cfg.threshold.dynamic:
                print(f"  [S3] Running dynamic thresholding with method: "
                      f"{dynamic_method.upper()} (no TTA)")
                results.extend(run_streaming(
                    streamable, views, self.scores, self.train_s,
                    batch_size=self.cfg.tta.batch_size,
                    policies=streaming_policies(dynamic_method, streamable, self.scores,
                                                self.cfg.threshold),
                ))
            return results

        if scenario in (Scenario.S4_PRED, Scenario.S4_GATE):
            # `2026-09-21-claim-is-the-threshold-by-adaptation-grid`: S4 is two cells, not
            # one — bare "s4" would leave the run not saying which gate it used.
            gate = "frozen" if scenario is Scenario.S4_PRED else "dynamic"
            adaptive = self._adaptive_only(executors)
            if not adaptive:
                print(f"  [S4-{gate.upper()}] No DL models available — skipping S4.")
                return []
            results = []
            for dynamic_method in self.cfg.threshold.dynamic:
                print(f"  [S4-{'PRED' if gate == 'frozen' else 'GATE'}] "
                      f"TTA + Dynamic threshold ({dynamic_method.upper()})")
                results.extend(run_streaming(
                    adaptive, views, self.scores, self.train_s,
                    batch_size=self.cfg.tta.batch_size,
                    tta_manager=self.tta_manager,
                    policies=streaming_policies(dynamic_method, adaptive, self.scores,
                                                self.cfg.threshold),
                    gate=gate,
                ))
            return results

        raise AssertionError(f"unhandled scenario {scenario}")

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def _evaluate_results(self, results: list[CellResult], threshold_methods: list):
        for result in results:
            executor = next(
                (e for e in self.executors if e.model_name == result.model_name), None)
            if executor is None:
                raise RuntimeError(f"No executor named {result.model_name!r} to evaluate.")

            meta = self.views["meta"]
            alignment = PointAlignment.for_resolution(
                executor.score_resolution, meta["window"], meta["stride"],
                y_point=self.views["y_test_point"], y_window=self.views["y_test"],
                y_raw=self.views["y_test_raw"],
            )
            s_test_raw = flatten_scores(result.anomaly_score_test)
            alignment.check(s_test_raw, result.model_name)

            # Raw scores are what a streaming threshold consumes and the model does not
            # depend on the threshold, so keep them: a threshold sweep then never needs
            # the model rerun.
            if result.scenario.saves_raw_scores:
                self.artifacts.save_raw_scores(
                    result.scenario.value, result.model_name,
                    val=np.asarray(self.scores[result.model_name]["val"]),
                    test=s_test_raw,
                    label=alignment.labels,
                    resolution=executor.score_resolution.value,
                )

            scored = self._orient(result, executor, alignment, s_test_raw)

            q_name = quantile_name(self.cfg.threshold.target_fpr)
            q_value = quantile_threshold(scored.s_train, self.cfg.threshold.target_fpr,
                                         method="linear")
            gating_ratio = float(np.mean(scored.s_test < q_value))
            print(f"  [{result.model_name}] Gating Ratio: {gating_ratio:.2%} "
                  f"(Threshold {q_name}: {q_value:.6f})")

            for decision in self._decisions(result, scored, threshold_methods):
                self._evaluate_and_save(result, scored, decision)

    def _orient(self, result: CellResult, executor, alignment: PointAlignment,
                s_test_raw: np.ndarray) -> "_Scored":
        """Orient the scores higher-is-worse and line them up with the labels."""
        train_raw = flatten_scores(result.anomaly_score_train)
        direction = getattr(executor, "score_direction", "higher_is_worse")
        # Both calls normalise against the same training statistics, so mu/std on the
        # processor stay the training ones whichever split is being oriented.
        _, s_val = self.score_processor.process(
            train_raw, self.scores[executor.model_name]["val"], direction=direction
        )
        s_train, s_test = self.score_processor.process(train_raw, s_test_raw, direction=direction)
        return _Scored(
            alignment=alignment, s_train=s_train, s_val=s_val, s_test=s_test,
            score_points=alignment.points(s_test),
            dim_points=alignment.dim_points(result.anomaly_score_dim),
            train_trace=alignment.train_trace(s_train),
        )

    def _decisions(self, result: CellResult, scored: "_Scored", threshold_methods: list):
        """The decisions to evaluate for a result: the one a streaming policy already made
        (S3/S4), or one per static threshold calibrated on the held-out validation split
        (S1/S2)."""
        alignment = scored.alignment
        if result.scenario.streams_threshold:
            trace = result.threshold_trace
            yield _Decision(
                threshold_method="dynamic", threshold_type="Adaptive",
                threshold_value=float(np.mean(trace)) if trace is not None else 0.0,
                prediction=alignment.points(result.prediction_dyn).astype(np.int32),
                audit=False,   # the threshold moved; one value cannot explain it
                threshold_trace=alignment.points(trace) if trace is not None else None,
            )
            return

        for threshold_method in threshold_methods:
            policy = build_policy(threshold_method, self.cfg.threshold)
            threshold_value = policy.calibrate(
                scored.s_val, test_scores=scored.score_points, test_labels=alignment.labels
            )
            raw_prediction, _ = policy.predict(scored.s_test)
            prediction = alignment.points(raw_prediction)
            print(f"    [{policy.name}] th={threshold_value:.4f} "
                  f"| anomaly rate {float(np.mean(prediction)):.2%}")
            yield _Decision(
                threshold_method=policy.name,
                threshold_type="Oracle" if policy.supervised else "Unsupervised",
                threshold_value=threshold_value, prediction=prediction,
            )

    def _evaluate_and_save(self, result: CellResult, scored: "_Scored",
                           decision: "_Decision") -> None:
        """Print the diagnostics, build the row, record it, and save the artifacts."""
        y_true = scored.alignment.labels
        _print_diagnostics(result.model_name, y_true, decision.prediction, scored.score_points,
                           decision.threshold_value, decision.audit)
        row = self.collector.add(self.evaluator.evaluate(
            result.model_name, y_true, decision.prediction, scored.score_points,
            threshold_value=decision.threshold_value,
            scenario=result.label,
            threshold_method=decision.threshold_method,
            threshold_type=decision.threshold_type,
            anomaly_score_dim=scored.dim_points,
            train_mu=self.score_processor.mu,
            train_std=self.score_processor.std,
            train_s=result.train_s,
            update_s=result.update_s,
            infer_ms=result.infer_ms,
            tta_contamination=result.tta_contamination,
            update_ratio=result.update_ratio,
            seed=self.cfg.train.seed,
        ))
        self.artifacts.save(
            result.model_name, result.label.lower(), decision.threshold_method,
            row["Threshold_Value"], y_true, decision.prediction, scored.score_points,
            dim_score=scored.dim_points,
            anomaly_score_train=scored.train_trace,
            threshold_trace=decision.threshold_trace,
        )


@dataclass(frozen=True)
class _Scored:
    """One result's oriented scores, lined up with the labels of its resolution."""
    alignment: PointAlignment
    s_train: np.ndarray
    s_val: np.ndarray
    s_test: np.ndarray
    score_points: np.ndarray
    dim_points: np.ndarray | None
    train_trace: np.ndarray


@dataclass(frozen=True)
class _Decision:
    """One threshold decision to evaluate and save: a row of metrics.csv."""
    threshold_method: str
    threshold_type: str
    threshold_value: float
    prediction: np.ndarray
    audit: bool = True
    threshold_trace: np.ndarray | None = None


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
