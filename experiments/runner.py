"""
ExperimentPipeline — top-level orchestrator.

Consumes an `ExperimentConfig` (see `tsad/config.py`) and runs:
    load → preprocess → fit → score → cells → evaluate → save.

This module composes the `tsad` library; the library never imports from here.
"""
from __future__ import annotations

import dataclasses
import sys
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from tsad.adaptation import TTACalibration, TTAManager
from tsad.config import ExperimentConfig
from tsad.data import Preprocessor, load_asd_machine, load_smd_machine
from tsad.evaluation import Evaluator, PointAlignment, ScoreProcessor
from tsad.thresholds import build_policy
from tsad.thresholds.base import display_name
from tsad.thresholds.static import QuantilePolicy
from tsad.utils import Logger
from tsad.utils.timing import timed

from experiments.cells.result import CellResult, Scenario
from experiments.cells.s1_offline import run_s1_offline
from experiments.cells.s3_threshold import run_s3_threshold
from experiments.cells.streaming import run_streaming
from experiments.artifacts import ArtifactWriter
from experiments.fitting import build_detectors, fit_detectors, score_detectors
from experiments.gate import gate_tau_for
from experiments.policies import streaming_policies
from experiments.results import ResultCollector
from experiments.run_folder import RunFolder, split_label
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
        self.detectors: list = []
        # Per model name: the labels of its resolution and how its scores line up with them.
        self.alignments: dict[str, PointAlignment] = {}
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
        # Timing the runner measures per model name and hands to the cells: fit time, the
        # validation split's scoring and calibration, and the time to score the test windows
        # offline (S1's inference time).
        self.timing: dict = {}

    @property
    def stream_batch(self) -> int:
        """Windows per stream batch: the active method's own value (`tta.method`, whether or
        not adaptation is enabled, because the batch also sets the streaming threshold's steps
        and, in the cells that adapt, the detrender's update clock)."""
        cfg = self.cfg
        return cfg.candi.batch_size if cfg.tta.method == "candi" else cfg.tta.batch_size

    def run(self, model_names: list, scenarios: list) -> pd.DataFrame:
        # Seeded per experiment, not once per process: `run.py` runs many experiments in
        # one process, and each must start from the same RNG state as if it ran alone.
        seed_everything(self.cfg.train.seed)
        self.folder = RunFolder(self.dataset, self.machine, model_names, self.cfg, scenarios)
        self.collector = ResultCollector(self.dataset, self.machine, self.folder.metrics_file)
        self.artifacts = ArtifactWriter(self.folder, self.machine, self.cfg)
        print(f"  [TTA] Initializing with method: "
              f"{self.folder.adapter.upper() if self.folder.adapter != 'none' else 'OFF'}")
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
            detectors = build_detectors(self.cfg, model_names, self.views["meta"])
            fit_timing = fit_detectors(detectors, self.views)
            self.detectors = detectors
            meta = self.views["meta"]
            self.alignments = {
                e.model_name: PointAlignment.for_resolution(
                    e.score_resolution, meta["window"], meta["stride"],
                    y_point=self.views["y_test_point"], y_window=self.views["y_test"])
                for e in detectors
            }

            print("[4/5] Scoring train/test windows...")
            self.scores, score_timing, self.calibration = score_detectors(
                detectors, self.views, self.cfg, self.alignments)
            self.timing = {
                name: {**fit_timing[name], **score_timing[name],
                       "Validation time (s)": fit_timing[name]["Validation time (s)"] + score_timing[name]["Validation time (s)"]}
                for name in fit_timing
            }
            self._s2_results = None        # S2's stream, kept for `ThresholdConfig.s4_on_s2_scores`
            # No-op when `tta.enabled` is False; it still exists so cells dispatch uniformly.
            self.tta_manager = TTAManager(
                self.cfg.tta, self.cfg.candi, self.views["meta"]["window"],
                self.calibration,
            )

            print(f"[5/5] Running scenarios: {scenarios}...")
            for scenario_name in scenarios:
                if (self.cfg.threshold.s2_gate_per_threshold and self.cfg.tta.enabled
                        and Scenario.parse(scenario_name) is Scenario.S2):
                    self._run_s2_each_gate(detectors)
                    continue
                results = self._run_scenario(scenario_name, detectors)
                self._evaluate_results(results, self._static_for(scenario_name))

            print("Finalizing & saving results...")
            self.collector.save()
            print(f"Metrics saved to: {self.folder.metrics_file}")
            return pd.DataFrame(self.collector.rows)    # this run's rows; the file also holds the other adapters'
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
    def _adaptive_only(detectors):
        adaptive = [e for e in detectors if getattr(e, "is_adaptive", False)]
        skipped = [e.model_name for e in detectors if not getattr(e, "is_adaptive", False)]
        if skipped:
            print(f"  [FILTER] Skipping non-DL models for TTA scenario: {skipped}")
        return adaptive

    # ------------------------------------------------------------------
    # Scenarios
    # ------------------------------------------------------------------
    def _fresh_start(self, detectors) -> None:
        """Every stream starts from the fitted model, never from another cell's adaptation."""
        for detector in detectors:
            detector.restore()
        self.tta_manager.reset()

    def _s4_on_s2_scores(self, s2_results: list[CellResult], detectors) -> list[CellResult]:
        """S4-gate read off S2's stream (`ThresholdConfig.s4_on_s2_scores`): each streaming threshold walks S2's adapted test
        scores, calibrated on S1's validation scores. The model adapted once, under S2's static gate; the threshold only
        reads the result, so no second stream runs."""
        extra = []
        for dynamic_method in self.cfg.threshold.dynamic:
            print(f"  [S4-GATE] Running dynamic thresholding with method: {dynamic_method.upper()} (on S2's adapted scores)")
            for s2 in s2_results:
                detector = next(d for d in detectors if d.model_name == s2.model_name)
                scores = {s2.model_name: {**self.scores[s2.model_name], "test": self.alignments[s2.model_name].rows(s2.anomaly_score_test)}}
                (walked,) = run_s3_threshold(
                    [detector], len(self.views["y_test"]), scores, {s2.model_name: s2.timing},
                    streaming_policies(dynamic_method, [detector], self.scores, self.cfg.threshold),
                    batch_size=self.stream_batch)
                extra.append(dataclasses.replace(
                    s2, label=f"S4-GATE+DYN_{dynamic_method.upper()}+{s2.label.split('+', 1)[1]}", scenario=Scenario.S4_GATE,
                    timing=walked.timing, prediction_dyn=walked.prediction_dyn, threshold_trace=walked.threshold_trace))
        return extra

    def _run_s2_each_gate(self, detectors) -> None:
        """S2 with one stream per static threshold (`ThresholdConfig.s2_gate_per_threshold`): the model adapts under that
        threshold's own frozen gate, and only that threshold's row is read off the stream it gated."""
        th = self.cfg.threshold
        if th.s4_on_s2_scores and th.gate_risk is None:
            raise ValueError("s4_on_s2_scores reads S4 off one S2 stream; with s2_gate_per_threshold set gate_risk or turn it off")
        adaptive = self._adaptive_only(detectors)
        if not adaptive:
            print("  [S2] No DL models available — skipping S2.")
            return
        original = dict(self.calibration)
        try:
            for method in self._static_for("s2"):
                print(f"  [S2] TTA gated by the {method} threshold")
                self._fresh_start(adaptive)
                for d in adaptive:
                    name = d.model_name
                    tau = gate_tau_for(method, original[name], self.cfg.tta, th,
                                       test_scores=self.scores[name]["test"], test_labels=self.alignments[name].labels)
                    print(f"  - [{name}] {method} gate tau={tau:.6f}")
                    self.calibration[name] = dataclasses.replace(original[name], gate_tau=tau, gate_replaces_curation=True)
                results = run_streaming(adaptive, self.views, self.scores, self.timing, self.alignments,
                                        batch_size=self.stream_batch, tta_manager=self.tta_manager)
                self._evaluate_results(results, [method])
        finally:
            self.calibration.update(original)
            self._s2_results = None

    def _static_for(self, scenario_name: str) -> list:
        """The static thresholds a scenario reads. The best-F1 oracle is chosen on the test labels, so it is a ceiling
        for the frozen detector (S1) only: in S2 it would gate the adaptation with the labels it is evaluated on."""
        static = list(self.cfg.threshold.static)
        if Scenario.parse(scenario_name) is Scenario.S1:
            return static
        return [m for m in static if m != "best_f1"]

    def _run_scenario(self, scenario_name: str, detectors) -> list[CellResult]:
        scenario = Scenario.parse(scenario_name)
        views = self.views

        self._fresh_start(detectors)

        if scenario is Scenario.S1:
            return run_s1_offline(detectors, self.scores, self.timing)

        if scenario.adapts and not self.cfg.tta.enabled:
            print(f"  [{scenario.name}] tta.enabled is False — skipping, the cell adapts.")
            return []

        if scenario is Scenario.S2:
            adaptive = self._adaptive_only(detectors)
            if not adaptive:
                print("  [S2] No DL models available — skipping S2.")
                return []
            results = self._s2_results = run_streaming(
                adaptive, views, self.scores, self.timing, self.alignments,
                batch_size=self.stream_batch,
                tta_manager=self.tta_manager,
            )
            return results

        if scenario is Scenario.S3:
            results = []
            for dynamic_method in self.cfg.threshold.dynamic:
                print(f"  [S3] Running dynamic thresholding with method: "
                      f"{dynamic_method.upper()} (no TTA, on S1's stored scores)")
                results.extend(run_s3_threshold(
                    detectors, len(views["y_test"]), self.scores, self.timing,
                    streaming_policies(dynamic_method, detectors, self.scores,
                                       self.cfg.threshold),
                    batch_size=self.stream_batch,
                ))
            return results

        if scenario is Scenario.S4_GATE:
            adaptive = self._adaptive_only(detectors)
            if not adaptive:
                print("  [S4-GATE] No DL models available — skipping S4-gate.")
                return []
            if self.cfg.threshold.s4_on_s2_scores and self.cfg.threshold.gate_risk is None:
                if self._s2_results is None:        # S2 did not run in this process: its stream is run here
                    self._s2_results = run_streaming(
                        adaptive, views, self.scores, self.timing, self.alignments,
                        batch_size=self.stream_batch, tta_manager=self.tta_manager)
                return self._s4_on_s2_scores(self._s2_results, adaptive)
            results = []
            for dynamic_method in self.cfg.threshold.dynamic:
                print(f"  [S4-GATE] TTA + Dynamic threshold ({dynamic_method.upper()})")
                # Each threshold adapts the model under its own gate, so each stream starts
                # from the fitted model (`reference/M2N2/Exp/MLP.py:174` reloads per online run).
                self._fresh_start(adaptive)
                gate_policies = None
                if self.cfg.threshold.gate_method is not None:
                    gate_policies = streaming_policies(self.cfg.threshold.gate_method, adaptive, self.scores, self.cfg.threshold)
                elif self.cfg.threshold.gate_risk is not None:
                    gate_policies = streaming_policies(
                        dynamic_method, adaptive, self.scores,
                        dataclasses.replace(self.cfg.threshold, target_fpr=self.cfg.threshold.gate_risk,
                                            peak_fence_k=self.cfg.threshold.peak_fence_gate_k))
                results.extend(run_streaming(
                    adaptive, views, self.scores, self.timing, self.alignments,
                    batch_size=self.stream_batch,
                    tta_manager=self.tta_manager,
                    policies=streaming_policies(dynamic_method, adaptive, self.scores,
                                                self.cfg.threshold),
                    gate_policies=gate_policies,
                ))
            return results

        raise AssertionError(f"unhandled scenario {scenario}")

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def _evaluate_results(self, results: list[CellResult], threshold_methods: list):
        for result in results:
            detector = next(
                (e for e in self.detectors if e.model_name == result.model_name), None)
            if detector is None:
                raise RuntimeError(f"No detector named {result.model_name!r} to evaluate.")

            alignment = self.alignments[result.model_name]
            s_test_raw = alignment.rows(result.anomaly_score_test)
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
                    resolution=detector.score_resolution.value,
                )

            scored = self._orient(result, detector, alignment, s_test_raw)

            for decision in self._decisions(result, scored, threshold_methods):
                self._evaluate_and_save(result, scored, decision)

    def _orient(self, result: CellResult, detector, alignment: PointAlignment,
                s_test_raw: np.ndarray) -> "_Scored":
        """Orient the scores higher-is-worse and line them up with the labels."""
        train_raw = alignment.rows(result.anomaly_score_train)
        direction = getattr(detector, "score_direction", "higher_is_worse")
        # Both calls normalise against the same training statistics, so mu/std on the
        # processor stay the training ones whichever split is being oriented.
        _, s_val = self.score_processor.process(
            train_raw, self.scores[detector.model_name]["val"], direction=direction
        )
        s_train, s_test = self.score_processor.process(train_raw, s_test_raw, direction=direction)
        baseline_points = None
        if result.scenario.adapts:   # the frozen model's test scores (S1's), to plot beside the adapted ones
            _, s_baseline = self.score_processor.process(
                train_raw, self.scores[detector.model_name]["test"], direction=direction)
            baseline_points = alignment.points(s_baseline)
        return _Scored(
            alignment=alignment, s_train=s_train, s_val=s_val, s_test=s_test,
            score_points=alignment.points(s_test),
            dim_points=alignment.dim_points(result.anomaly_score_dim),
            val_trace=alignment.train_trace(s_val),
            baseline_points=baseline_points,
        )

    def _decisions(self, result: CellResult, scored: "_Scored", threshold_methods: list):
        """The decisions to evaluate for a result: the one a streaming policy already made
        (S2's dynamic rows, S3/S4), or one per static threshold calibrated on the held-out validation split
        (S1/S2)."""
        alignment = scored.alignment
        if result.prediction_dyn is not None:
            trace = result.threshold_trace
            yield _Decision(
                threshold_method="dynamic", threshold_type="Dynamic",
                threshold_label=display_name(split_label(result.label)[2]),
                threshold_value=float(np.mean(trace)) if trace is not None else 0.0,
                prediction=alignment.points(result.prediction_dyn).astype(np.int32),
                audit=False,   # the threshold moved; one value cannot explain it
                threshold_trace=alignment.points(trace) if trace is not None else None,
            )
            return

        for threshold_method in threshold_methods:
            policy = build_policy(threshold_method, self.cfg.threshold)
            threshold_value, calibrate_s = timed(
                policy.calibrate, scored.s_val, test_scores=scored.score_points, test_labels=alignment.labels
            )
            raw_prediction, _ = policy.predict(scored.s_test)
            prediction = alignment.points(raw_prediction)
            print(f"    [{policy.name}] th={threshold_value:.4f} "
                  f"| anomaly rate {float(np.mean(prediction)):.2%}")
            yield _Decision(
                threshold_method=policy.name,
                threshold_type="Oracle" if policy.supervised else "Static",
                threshold_label=display_name(policy.name),
                threshold_value=threshold_value, prediction=prediction,
                target_fpr=policy.target_fpr if isinstance(policy, QuantilePolicy) else None,
                calibrate_s=calibrate_s,
            )

    def _evaluate_and_save(self, result: CellResult, scored: "_Scored",
                           decision: "_Decision") -> None:
        """Print the diagnostics, build the row, record it, and save the artifacts."""
        y_true = scored.alignment.labels
        scenario, tta, _ = split_label(result.label)
        _print_diagnostics(result.model_name, y_true, decision.prediction, scored.score_points,
                           decision.threshold_value, decision.audit)
        row = self.collector.add(self.evaluator.evaluate(
            result.model_name, y_true, decision.prediction, scored.score_points,
            threshold_value=decision.threshold_value,
            scenario=scenario,
            tta=tta,
            threshold_method=decision.threshold_label,
            threshold_type=decision.threshold_type,
            anomaly_score_dim=scored.dim_points,
            timing={**result.timing,
                    "Validation time (s)": result.timing.get("Validation time (s)", 0.0) + decision.calibrate_s},
            anomalies_trained_on=result.anomalies_trained_on,
            update_ratio=result.update_ratio,
            adaptation=result.adaptation,
            seed=self.cfg.train.seed,
            target_fpr=decision.target_fpr,
        ))
        self.artifacts.save(
            result.model_name, result.label.lower(), decision.threshold_method,
            row["Threshold value"], y_true, decision.prediction, scored.score_points,
            dim_score=scored.dim_points,
            anomaly_score_val=scored.val_trace,
            threshold_trace=decision.threshold_trace,
            baseline_score=scored.baseline_points,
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
    val_trace: np.ndarray
    baseline_points: np.ndarray | None = None   # adapting cells only


@dataclass(frozen=True)
class _Decision:
    """One threshold decision to evaluate and save: a row of metrics.csv."""
    threshold_method: str   # the artifact folder's name; "dynamic" for a streaming policy
    threshold_type: str
    threshold_label: str    # the policy as the Threshold column shows it
    threshold_value: float
    prediction: np.ndarray
    audit: bool = True
    threshold_trace: np.ndarray | None = None
    target_fpr: float | None = None   # a quantile row's own level; None = cfg.threshold.target_fpr
    calibrate_s: float = 0.0          # seconds the static threshold took to calibrate on the validation split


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
