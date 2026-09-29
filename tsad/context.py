"""
ExperimentContext — orchestrator state owned by ExperimentPipeline.

Holds the resolved `ExperimentConfig`, the run directory, the TTA manager,
and the in-flight result rows / artifacts. It is orchestrator state rather
than library state; `ExperimentPipeline` in `experiments/runner.py` owns it.
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tsad.adaptation import TTAManager
from tsad.reporting import run_visual_suite
from tsad.config import RUNS_DIR, ExperimentConfig


class ExperimentContext:
    def __init__(self, dataset: str, machine: str, model_names: list, cfg: ExperimentConfig):
        self.dataset = dataset
        self.machine = machine
        self.model_names = model_names
        self.cfg = cfg

        # Global side-effects: seeding (device is read directly from config.DEVICE).
        import torch
        seed = cfg.train.seed
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = True

        self.runs_root = RUNS_DIR

        # Run directory: runs/<DATASET>/<MACHINE>/<sorted_model_tag>[/<tta_method>]
        model_tag = "_".join(sorted(m.lower() for m in model_names))
        self.run_dir = self.runs_root / self.dataset / self.machine / model_tag
        if cfg.tta.enabled:
            self.run_dir = self.run_dir / cfg.tta.method.lower()
        # Detrending changes the numbers, so it must not share a directory with a run
        # that had it off.
        if cfg.tta.detrend:
            self.run_dir = self.run_dir / "detrend"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Persist the resolved config alongside metrics for reproducibility.
        with open(self.run_dir / "config.json", "w") as f:
            json.dump(_serialise(cfg), f, indent=4, default=str)

        # State
        self.data_pack = None
        self.executors = []
        self.results = []
        self.preprocessor = None
        # Per-model train/val/test scores, keyed by model_name — the context's own state,
        # not the detector's: a detector returns what it computed (`score()` -> `ScoreResult`)
        # and never carries a run's scores as one of its own mutable fields
        # (`2026-09-21-module-interfaces`, ticket 08).
        self.scores: dict = {}

        # TTA Manager (no-op when cfg.tta.enabled is False; the manager still
        # exists so scenarios can dispatch through it uniformly).
        method = cfg.tta.method if cfg.tta.enabled else "none"
        print(f"  [TTA] Initializing with method: {method.upper()}")
        self.tta_manager = TTAManager(self, method=method)

    def model_params(self, model_name: str) -> dict:
        """Resolved per-model hyperparameters from cfg.models."""
        name = model_name.lower().replace("-", "_")
        mc = self.cfg.models.get(name)
        return dict(mc.params) if mc is not None else {}

    def add_result(self, row: dict):
        """Append a result row; print a one-line summary as it streams in."""
        row.update({"Dataset": self.dataset, "Machine": self.machine})
        self.results.append(row)

        model = row.get("Model", "?")
        scenario = row.get("Scenario", "?")
        th_name = row.get("Threshold", "?")
        f1 = row.get("F1", 0.0)
        f1_pa = row.get("F1_PA", 0.0)
        auprc = row.get("AUPRC", 0.0) or 0.0
        th_val = row.get("Threshold_Value", 0.0)
        contamination = row.get("TTA_Contamination", 0.0) or 0.0
        update_ratio = row.get("Update_Ratio", 0.0) or 0.0
        sep_gap = row.get("Sep_Gap", float("nan"))
        print(
            f"  - [{model}][{scenario}][{th_name}] "
            f"F1={f1:.4f} (PA={f1_pa:.4f}) | AUPRC={auprc:.4f} | Thr={th_val:.4f} "
            f"| Contam={contamination:.2%} | UpdRatio={update_ratio:.2%} | Sep={sep_gap:.2f}"
        )

    def save_results(self) -> pd.DataFrame:
        """Persist the result rows to metrics.csv. Returns the dataframe (possibly empty)."""
        if not self.results:
            return pd.DataFrame()
        df = pd.DataFrame(self.results)
        df.to_csv(self.run_dir / "metrics.csv", index=False)
        return df

    def save_artifacts(
        self,
        model_name: str,
        scenario: str,
        threshold_method: str,
        label: np.ndarray,
        prediction: np.ndarray,
        anomaly_score: np.ndarray,
        dim_score: np.ndarray | None = None,
        threshold_trace: np.ndarray | None = None,
        audit_threshold: bool = True,
    ):
        """Saves numpy arrays + plots in a flattened folder (avoids Windows MAX_PATH)."""
        tta_tag = f"_{self.tta_manager.method.lower()}" if "tta" in scenario.lower() else ""
        folder_name = (
            f"{scenario.lower()}{tta_tag}_{model_name}_{threshold_method}"
            .lower().replace(" ", "_")
        )
        art_dir = self.run_dir / folder_name

        # Wipe + recreate so stale plots from a previous run never linger.
        if art_dir.exists():
            shutil.rmtree(art_dir)
        os.makedirs(art_dir, exist_ok=True)

        np.save(art_dir / "anomaly_score.npy", anomaly_score)
        np.save(art_dir / "label.npy", label)
        np.save(art_dir / "prediction.npy", prediction)

        # Find the matching result row to pull threshold value + diagnostics.
        threshold = 0.0
        res_row = None
        for res in self.results:
            if (res["Model"] == model_name
                and scenario.upper() in res["Scenario"]
                and res["Threshold"] == threshold_method):
                threshold = res.get("Threshold_Value", 0.0)
                res_row = res
                break
        if threshold == 0.0:
            print(f"    [WARN] Could not find threshold for {model_name} in {scenario.upper()}. Using 0.0 as fallback.")

        # Per-group (TP/FP/FN) feature attribution
        if dim_score is not None:
            for group_name, mask in [
                ("tp", (prediction == 1) & (label == 1)),
                ("fp", (prediction == 1) & (label == 0)),
                ("fn", (prediction == 0) & (label == 1)),
            ]:
                if np.any(mask):
                    feat_imp = np.mean(dim_score[mask], axis=0)
                    feat_df = pd.DataFrame({
                        "Feature_Index": range(len(feat_imp)),
                        "Importance": feat_imp,
                    }).sort_values("Importance", ascending=False)
                    feat_df.to_csv(art_dir / f"feature_importance_{group_name}.csv", index=False)
                    print(f"    [Feature Importance][{group_name.upper()}] Top-3: "
                          f"{feat_df['Feature_Index'].iloc[:3].tolist()}")

        # Consistency check: the reported threshold must reproduce the reported decisions.
        # A streaming policy has no single threshold to check against, so it is skipped.
        if audit_threshold:
            raw_pred = (anomaly_score >= threshold).astype(int)
            mismatch = int(np.sum(raw_pred != prediction))
            if mismatch:
                print(f"    [DIAG] Prediction Mismatch: {mismatch} points.")

        # Plot metadata
        w = self.cfg.preprocess.window
        s = self.cfg.preprocess.stride_test
        meta = f"{model_name} | {self.dataset}-{self.machine} | W={w} s={s} | {threshold_method}"

        anomaly_score_train = self.scores.get(model_name, {}).get("train")

        if res_row:
            m_tr = res_row.get("Mean_Train", 0.0)
            s_tr = res_row.get("Std_Train", 1.0)
            fpr = res_row.get("Test_Normal_FPR", 0.0)
            meta += f"\nBaseline: {m_tr:.2f} ± {s_tr:.2f} | Test Normal FPR: {fpr:.2%}"
        m_tr = res_row.get("Mean_Train", 0.0) if res_row else 0.0
        s_tr = res_row.get("Std_Train", 1.0) if res_row else 1.0

        run_visual_suite(
            anomaly_score, label, prediction, threshold, art_dir,
            meta=meta,
            anomaly_score_train=anomaly_score_train,
            dim_score=dim_score,
            train_mu=m_tr,
            train_std=s_tr,
            threshold_trace=threshold_trace,
        )


def _serialise(cfg: ExperimentConfig) -> dict:
    """asdict(cfg) but converts Path objects to strings."""
    def _walk(v):
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, dict):
            return {k: _walk(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [_walk(x) for x in v]
        return v
    return _walk(asdict(cfg))
