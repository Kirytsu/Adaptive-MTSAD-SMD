"""
ExperimentPipeline — top-level orchestrator.

Consumes an `ExperimentConfig` (see `tsad/config.py`) and runs:
    load → preprocess → fit → score → cells → evaluate → save.

This module composes the `tsad` library; the library never imports from here.
"""
from __future__ import annotations

import sys
from typing import Iterable

import numpy as np
import pandas as pd

from tsad.config import ExperimentConfig
from tsad.data import load_asd_machine, load_smd_machine
from tsad.evaluation import Evaluator, ScoreProcessor
from tsad.thresholds import build_policy
from tsad.thresholds.registry import quantile_name
from tsad.data import Preprocessor, expand_windows
from tsad.context import ExperimentContext
from tsad.detectors.registry import build_detector, input_key, is_deep, resolve
from tsad.utils import Logger

from experiments.cells.s1_offline import run_s1_offline
from experiments.cells.s2_streaming import run_s2_streaming
from experiments.cells.s3_dynamic import run_s3_dynamic
from experiments.cells.s4_tta_dynamic import run_s4_tta_dynamic


class ExperimentPipeline:
    def __init__(self, cfg: ExperimentConfig, dataset: str, machine: str):
        self.cfg = cfg
        self.dataset = dataset
        self.machine = machine
        self.ctx: ExperimentContext | None = None
        self.evaluator: Evaluator | None = None
        self.score_processor: ScoreProcessor | None = None

    def run(self, model_names: list, scenarios: list):
        self.ctx = ExperimentContext(self.dataset, self.machine, model_names, self.cfg)
        self.ctx.preprocessor = Preprocessor(self.ctx)
        self.evaluator = Evaluator(self.ctx)
        self.score_processor = ScoreProcessor(norm_type=self.cfg.threshold.score_norm)

        original_stdout = sys.stdout
        try:
            log_file = self.ctx.run_dir / "run_log.txt"
            sys.stdout = Logger(log_file)

            print("=" * 60)
            print(f"EXPERIMENT: {self.dataset} | Machine: {self.machine}")
            print(f"Run Path  : {self.ctx.run_dir}")
            print("=" * 60)

            print("\n[1/5] Loading data...")
            raw_data = self._load_raw_data()

            print("[2/5] Preprocessing data...")
            self.ctx.data_pack = self.ctx.preprocessor.process(raw_data)

            print(f"[3/5] Fitting models: {model_names}...")
            executors = self._build_executors(model_names)
            self._fit_executors(executors, self.ctx.data_pack)
            self.ctx.executors = executors

            print("[4/5] Scoring train/test windows...")
            self._score_executors(executors, self.ctx.data_pack)

            print(f"[5/5] Running scenarios: {scenarios}...")
            for scenario in scenarios:
                results = self._run_scenario(scenario, executors, self.ctx.data_pack)
                self._evaluate_results(
                    results, self.cfg.threshold.static, self.ctx.data_pack["y_test_point"]
                )

            print("Finalizing & saving results...")
            self.ctx.save_results()
            print(f"Metrics saved to: {self.ctx.run_dir / 'metrics.csv'}")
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
        pack_meta = self.ctx.data_pack["meta"]
        n_feat = pack_meta["n_feat"]
        window = pack_meta["window"]

        def detector_config(name: str) -> dict:
            """Per-model params plus the seed every detector is entitled to.

            `detrend`/`gamma` are passed to every detector, deep or classical: each
            executor's own `fit()` decides whether to call `build_detrender()` at all
            (isolation_forest.py/pca.py now do; mean_floor/pca_floor still don't), so an
            executor that never asks for one is unaffected by the flag being present.
            """
            return {
                **self.ctx.model_params(name),
                "seed": self.cfg.train.seed,
                "detrend": self.cfg.tta.detrend,
                "gamma": self.cfg.tta.gamma,
            }

        def deep_config(name: str) -> dict:
            """Merge per-model params with the relevant slice of cfg.train + cfg.preprocess."""
            config = detector_config(name)
            # Inject training-level params with high precedence (single source of truth).
            config["EPOCHS"] = self.cfg.train.epochs
            config["BATCH_SIZE"] = self.cfg.train.batch_size
            config["lr"] = self.cfg.train.lr
            config["weight_decay"] = self.cfg.train.weight_decay
            return config

        keys = []
        for name in model_names:
            key = resolve(name)
            if key not in keys:
                keys.append(key)

        executors = [
            build_detector(
                key,
                deep_config(key) if is_deep(key) else detector_config(key),
                n_feat,
                window,
            )
            for key in keys
        ]
        if not executors:
            raise ValueError(f"No supported models requested: {model_names}")
        return executors

    def _input_for_executor(self, executor, pack: dict, split: str) -> np.ndarray:
        return pack[input_key(executor, split)]

    # ------------------------------------------------------------------
    # Fit + score
    # ------------------------------------------------------------------
    def _fit_executors(self, executors, pack: dict):
        for executor in executors:
            x_train = self._input_for_executor(executor, pack, "train")
            print(f"  - Fitting {executor.model_name} on {x_train.shape}")
            executor.fit(x_train)
            # Anything a detector must learn from data it was not fitted on — LSTM-AE's
            # Mahalanobis statistics, CANDI's reference sets — comes from here.
            executor.calibrate(self._input_for_executor(executor, pack, "val"))
            executor.snapshot()

    def _score_executors(self, executors, pack: dict):
        """Scores each executor once and stores the result on the context
        (`self.ctx.scores`), keyed by model name — a detector returns what it computed
        and never carries a run's scores as one of its own fields (ticket 08)."""
        for executor in executors:
            x_train = self._input_for_executor(executor, pack, "train")
            x_val = self._input_for_executor(executor, pack, "val")
            x_test = self._input_for_executor(executor, pack, "test")

            train_score, train_dim = executor.score(x_train)
            # Held out from fitting: this is what a threshold policy calibrates on.
            val_score, _ = executor.score(x_val)
            with executor.time_inference():
                test_score, test_dim = executor.score(x_test)

            scores = {
                "train": self._as_flat_score(train_score),
                "dim_train": self._as_flat_dim(train_dim),
                "val": self._as_flat_score(val_score),
                "test": self._as_flat_score(test_score),
                "dim_test": self._as_flat_dim(test_dim),
            }
            self.ctx.scores[executor.model_name] = scores
            self._prepare_gate(executor, x_val, scores["val"])

            print(
                f"  - [{executor.model_name}] "
                f"train_windows={len(scores['train'])} "
                f"val_windows={len(scores['val'])} "
                f"test_windows={len(scores['test'])}"
            )

    def _prepare_gate(self, executor, x_val: np.ndarray, val_score: np.ndarray) -> None:
        """Give an adaptive detector the frozen threshold its gate needs.

        M2N2 gates per timestep, so the gate threshold is calibrated on per-timestep
        validation scores — the same quantity the stream will produce — rather than on the
        window means the reported thresholds use.
        """
        if not getattr(executor, "is_adaptive", False):
            return
        # CANDI builds its reference sets from these; M2N2 needs only their scores.
        executor.val_windows = x_val
        executor.point_scores_val = (
            np.asarray(val_score).reshape(-1)
            if executor.score_resolution == "timestep"
            else executor.point_scores(x_val).reshape(-1)
        )
        policy = build_policy("quantile", self.cfg.threshold)
        executor.gate_threshold = policy.calibrate(executor.point_scores_val)
        print(f"  - [{executor.model_name}] gate tau={executor.gate_threshold:.6f} "
              f"(per-timestep, from {len(executor.point_scores_val)} validation points)")

    @staticmethod
    def _as_flat_score(scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=np.float32)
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
        streamable = [e for e in executors if e.score_resolution != "raw_native"]
        skipped = [e.model_name for e in executors if e.score_resolution == "raw_native"]
        if skipped:
            print(f"  [FILTER] Skipping unwindowed models for a streaming scenario: {skipped}")
        return streamable

    # ------------------------------------------------------------------
    # Scenarios
    # ------------------------------------------------------------------
    def _run_scenario(self, scenario: str, executors, pack: dict) -> list[dict]:
        scenario_name = scenario.lower().strip()

        # Every cell starts from the fitted model, never from another cell's adaptation.
        for executor in executors:
            executor.restore()
        self.ctx.tta_manager.reset()

        if scenario_name == "s1":
            return run_s1_offline(executors, self.ctx.scores)

        if scenario_name in {"s2", "streaming", "s4_pred", "s4_gate"} and not self.cfg.tta.enabled:
            print(f"  [{scenario_name.upper()}] tta.enabled is False — skipping, the cell adapts.")
            return []

        if scenario_name in {"s2", "streaming"}:
            dl = self._filter_dl_models(executors)
            if not dl:
                print("  [S2] No DL models available — skipping S2.")
                return []
            return run_s2_streaming(
                dl, pack, self.ctx.tta_manager,
                tta_enabled=True,
                batch_size=self.cfg.tta.batch_size,
                scores=self.ctx.scores,
            )

        if scenario_name == "s3":
            streamable = self._filter_streaming_compatible(executors)
            if not streamable:
                print("  [S3] No streaming-compatible models available — skipping S3.")
                return []
            results = []
            for dm in self.cfg.threshold.dynamic:
                print(f"  [S3] Running dynamic thresholding with method: {dm.upper()} (no TTA)")
                results.extend(run_s3_dynamic(
                    streamable, pack, self.ctx.tta_manager,
                    tta_enabled=False,
                    batch_size=self.cfg.tta.batch_size,
                    policies=self._streaming_policies(dm, streamable),
                    scores=self.ctx.scores,
                ))
            return results

        if scenario_name in {"s4_pred", "s4_gate"}:
            # `2026-09-21-claim-is-the-threshold-by-adaptation-grid`: S4 is two cells, not
            # one — bare "s4" would leave the run not saying which gate it used.
            gate = "frozen" if scenario_name == "s4_pred" else "dynamic"
            dl = self._filter_dl_models(executors)
            if not dl:
                print(f"  [S4-{gate.upper()}] No DL models available — skipping S4.")
                return []
            results = []
            for dm in self.cfg.threshold.dynamic:
                print(f"  [S4-{'PRED' if gate == 'frozen' else 'GATE'}] "
                      f"TTA + Dynamic threshold ({dm.upper()})")
                results.extend(run_s4_tta_dynamic(
                    dl, pack, self.ctx.tta_manager,
                    batch_size=self.cfg.tta.batch_size,
                    policies=self._streaming_policies(dm, dl),
                    gate=gate,
                    scores=self.ctx.scores,
                ))
            return results

        raise ValueError(f"Unsupported scenario: {scenario}")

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
            policy.calibrate(self.ctx.scores[executor.model_name]["val"])
            policies[executor.model_name] = policy
        return policies

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def _to_points(self, per_window: np.ndarray) -> np.ndarray:
        """One value per window becomes one per timestep, so every number is reported at
        the resolution of the series rather than of the windowing."""
        meta = self.ctx.data_pack["meta"]
        return expand_windows(per_window, meta["window"], meta["stride"])

    # Resolutions already at their final evaluation grain — never expanded via
    # `_to_points`, and evaluated against their own label array in `_evaluate_results`
    # rather than the tiled `y_point` every windowed protocol shares.
    _NATIVE_RESOLUTIONS = ("timestep", "window_native", "raw_native")

    def _points_for(self, executor, values: np.ndarray) -> np.ndarray:
        """Per-timestep values from whatever resolution this detector scores at.

        A deep detector already reports one score per timestep, which is the resolution
        M2N2 reports at; a classical one scores whole windows, and its single decision
        covers every timestep beneath it. `window_native` (CANDI's own protocol) and
        `raw_native` (Alves's unwindowed floors) score one value per window/timestep too,
        but are never expanded: each is evaluated directly against its own label array, at
        whatever stride it was produced at (`_evaluate_results`).
        """
        if executor.score_resolution in self._NATIVE_RESOLUTIONS:
            return np.asarray(values)
        return self._to_points(values)

    def _evaluate_results(self, scenario_results: list[dict], threshold_methods: list, y_point: np.ndarray):
        for result in scenario_results:
            s_test_raw = self._as_flat_score(result["anomaly_score_test"])
            result["anomaly_score_train"] = self._as_flat_score(result["anomaly_score_train"])

            executor = next(
                (e for e in (self.ctx.executors or []) if e.model_name == result["model_name"]),
                None,
            )
            if executor is None:
                raise RuntimeError(f"No executor named {result['model_name']!r} to evaluate.")

            window = self.ctx.data_pack["meta"]["window"]
            # `window_native` is CANDI's own evaluation unit (`reference/CANDI/predictor.py`:
            # one score, one "any"-policy label, per window) — valid at any stride, so it
            # never routes through the point-level `y_point` the tiled protocols need.
            # `raw_native` (Alves's unwindowed floors) is the same idea one level finer:
            # one score, one label, per raw timestep, read straight off `y_test_raw`.
            native = executor.score_resolution in self._NATIVE_RESOLUTIONS
            if executor.score_resolution == "window_native":
                y_used = self.ctx.data_pack["y_test"]
            elif executor.score_resolution == "raw_native":
                y_used = self.ctx.data_pack["y_test_raw"]
            else:
                y_used = y_point
            expected = len(y_used) if native else len(y_used) // window
            if len(s_test_raw) != expected:
                raise RuntimeError(
                    f"{result['model_name']}: {len(s_test_raw)} scores for {expected} "
                    f"expected at {executor.score_resolution} resolution — the two are "
                    "not the same stream."
                )

            # Raw scores are what a streaming threshold consumes and the model does not
            # depend on the threshold, so keep them: a threshold sweep then never needs
            # the model rerun. S3 is saved separately from S1 because detrending moves
            # the scores while streaming.
            cell = result["scenario"].split("+")[0].lower()
            if cell in {"s1", "s3"}:
                np.savez(
                    self.ctx.run_dir / f"raw_scores_{cell}_{result['model_name']}.npz",
                    val=np.asarray(self.ctx.scores[result["model_name"]]["val"]),
                    test=s_test_raw,
                    label=y_used,
                    resolution=executor.score_resolution,
                )

            direction = getattr(executor, "score_direction", "higher_is_worse")
            train_raw = result["anomaly_score_train"]
            # Both calls normalise against the same training statistics, so mu/std on the
            # processor stay the training ones whichever split is being oriented.
            _, s_val = self.score_processor.process(
                train_raw, self.ctx.scores[executor.model_name]["val"], direction=direction
            )
            s_train, s_test = self.score_processor.process(
                train_raw, s_test_raw, direction=direction
            )

            score_points = self._points_for(executor, s_test)
            # For the timeline: the oriented train scores, one per stride_train step. A
            # timestep detector scores every position of every window, so the last column
            # is the one score per window end that lines up with the test axis.
            train_trace = s_train
            if executor.score_resolution == "timestep" and len(s_train) % window == 0:
                train_trace = s_train.reshape(-1, window)[:, -1]
            # Per-feature scores are one row per window; the masks they are indexed by
            # are per timestep, so they tile the same way the scores do. `window_native`
            # and `raw_native` scores are already one row per window/timestep and stay
            # that way; a plain "timestep" detector's *main* score needs no expansion but
            # its per-feature `dim` scores are still one row per window, so they still do.
            already_native_dims = executor.score_resolution in ("window_native", "raw_native")
            dim_points = result.get("anomaly_score_dim")
            if not already_native_dims and dim_points is not None and len(dim_points) == len(y_used) // window:
                dim_points = self._to_points(dim_points)

            q_name = quantile_name(self.cfg.threshold.target_fpr)
            q_value = np.quantile(s_train, 1.0 - self.cfg.threshold.target_fpr)
            gating_ratio = float(np.mean(s_test < q_value))
            print(f"  [{result['model_name']}] Gating Ratio: {gating_ratio:.2%} (Threshold {q_name}: {q_value:.6f})")

            # S3/S4 carry inline predictions
            has_dyn_pred = result["scenario"].upper().startswith(("S3", "S4"))
            if has_dyn_pred:
                threshold_trace = result.get("threshold_trace")
                th_value = float(np.mean(threshold_trace)) if threshold_trace is not None else 0.0
                prediction = self._points_for(executor, result["prediction_dyn"]).astype(np.int32)

                self.evaluator.evaluate(
                    result["model_name"], y_used, prediction, score_points,
                    threshold_value=th_value,
                    scenario=result["scenario"],
                    threshold_method="dynamic",
                    threshold_type="Adaptive",
                    dataset=self.dataset,
                    machine=self.machine,
                    anomaly_score_dim=dim_points,
                    train_mu=self.score_processor.mu,
                    train_std=self.score_processor.std,
                    train_s=result["train_s"],
                    update_s=result["update_s"],
                    infer_ms=result["infer_ms"],
                    tta_contamination=result["tta_contamination"],
                    update_ratio=result["update_ratio"],
                    seed=self.cfg.train.seed,
                    audit_threshold=False,   # the threshold moved; one value cannot explain it
                )
                self.ctx.save_artifacts(
                    result["model_name"], result["scenario"].lower(), "dynamic",
                    y_used, prediction, score_points,
                    dim_score=dim_points,
                    anomaly_score_train=train_trace,
                    threshold_trace=self._points_for(executor, threshold_trace)
                    if threshold_trace is not None else None,
                    audit_threshold=False,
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

                self.evaluator.evaluate(
                    result["model_name"], y_used, prediction, score_points,
                    threshold_value=threshold_value,
                    scenario=result["scenario"],
                    threshold_method=threshold_method,
                    threshold_type=th_type,
                    dataset=self.dataset,
                    machine=self.machine,
                    anomaly_score_dim=dim_points,
                    train_mu=self.score_processor.mu,
                    train_std=self.score_processor.std,
                    train_s=result["train_s"],
                    update_s=result["update_s"],
                    infer_ms=result["infer_ms"],
                    tta_contamination=result["tta_contamination"],
                    update_ratio=result["update_ratio"],
                    seed=self.cfg.train.seed,
                )
                self.ctx.save_artifacts(
                    result["model_name"], result["scenario"].lower(), threshold_method,
                    y_used, prediction, score_points,
                    dim_score=dim_points,
                    anomaly_score_train=train_trace,
                )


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
    pipeline.run(model_names=model_names, scenarios=scenarios)
    return pipeline.ctx.save_results()
