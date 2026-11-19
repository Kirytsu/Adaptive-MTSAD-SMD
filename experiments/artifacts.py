"""The artifact writer: arrays, feature-importance CSVs and plots for one scored cell."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tsad.config import ExperimentConfig
from tsad.evaluation.metrics import confusion_masks
from tsad.reporting import run_visual_suite

from experiments.run_folder import RunFolder


class ArtifactWriter:
    def __init__(self, folder: RunFolder, machine: str, cfg: ExperimentConfig):
        self.folder = folder
        self.machine = machine
        self.cfg = cfg

    def save_raw_scores(self, scenario: str, model_name: str, **arrays) -> None:
        """`raw_scores_<scenario>_<model>.npz`: the scores a threshold sweep re-reads."""
        np.savez(self.folder.raw_scores_file(scenario, model_name), **arrays)

    def save(
        self,
        model_name: str,
        scenario: str,
        threshold_method: str,
        threshold: float,
        label: np.ndarray,
        prediction: np.ndarray,
        anomaly_score: np.ndarray,
        dim_score: np.ndarray | None = None,
        anomaly_score_val: np.ndarray | None = None,
        threshold_trace: np.ndarray | None = None,
        baseline_score: np.ndarray | None = None,
    ) -> None:
        """Saves numpy arrays + plots in a flattened folder (avoids Windows MAX_PATH).
        `threshold` is the value the cell's result row recorded."""
        art_dir = self.folder.fresh_artifact_dir(scenario, threshold_method)

        np.save(art_dir / "anomaly_score.npy", anomaly_score)
        np.save(art_dir / "label.npy", label)
        np.save(art_dir / "prediction.npy", prediction)
        if threshold_trace is not None:
            np.save(art_dir / "threshold_trace.npy", threshold_trace)

        if threshold == 0.0:
            print(f"    [WARN] Could not find threshold for {model_name} in {scenario.upper()}. Using 0.0 as fallback.")

        # Per-group (TP/FP/FN/TN) feature attribution
        if dim_score is not None:
            masks = confusion_masks(label, prediction)
            for group_name in ("tp", "fp", "fn", "tn"):
                mask = masks[group_name.upper()]
                if np.any(mask):
                    feat_imp = np.mean(dim_score[mask], axis=0)
                    feat_df = pd.DataFrame({
                        "Feature_Index": range(1, len(feat_imp) + 1),   # 1-based, as SMD's interpretation_label
                        "Importance": feat_imp,
                    }).sort_values("Importance", ascending=False)
                    feat_df.to_csv(art_dir / f"feature_importance_{group_name}.csv", index=False)
                    print(f"    [Feature Importance][{group_name.upper()}] Top-3: "
                          f"{feat_df['Feature_Index'].iloc[:3].tolist()}")

        # Plot metadata
        pre = self.cfg.preprocess
        meta = {
            "model": model_name,
            "machine": self.machine,
            "scenario": scenario,
            "threshold_name": threshold_method,
            "params": (f"window {pre.window} | test stride {pre.stride_test} | "
                       f"seed {self.cfg.train.seed} | target FPR {self.cfg.threshold.target_fpr:.2%}"),
        }

        figures = run_visual_suite(
            anomaly_score, label, prediction, threshold,
            meta=meta,
            anomaly_score_val=anomaly_score_val,
            dim_score=dim_score,
            threshold_trace=threshold_trace,
            baseline_score=baseline_score,
        )
        for name, fig in figures.items():
            fig.savefig(art_dir / f"{name}.png")
            plt.close(fig)
