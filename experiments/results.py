"""The result collector: rows in, one printed line each, `metrics.csv` out."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


class ResultCollector:
    def __init__(self, dataset: str, machine: str, metrics_file: Path):
        self.dataset = dataset
        self.machine = machine
        self.metrics_file = metrics_file
        self.rows: list[dict] = []

    def add(self, row: dict) -> dict:
        """Append a result row, print a one-line summary as it streams in, and return the
        row as stored. Dataset and Machine are this run's, so the row builder leaves them
        out; they sit after Model."""
        full = {}
        for key, value in row.items():
            full[key] = value
            if key == "Model":
                full.update({"Dataset": self.dataset, "Machine": self.machine})
        row = full
        self.rows.append(row)

        model = row.get("Model", "?")
        scenario = row.get("Scenario", "?")
        th_name = row.get("Threshold", "?")
        f1 = row.get("F1", 0.0)
        f1_pa = row.get("F1_PA", 0.0)
        auprc = row.get("AUPRC", 0.0) or 0.0
        th_val = row.get("Threshold_Value", 0.0)
        trained_on = row.get("Anomalies_Trained_On", 0.0) or 0.0
        update_ratio = row.get("Update_Ratio", 0.0) or 0.0
        sep_gap = row.get("Sep_Gap", float("nan"))
        print(
            f"  - [{model}][{scenario}][{th_name}] "
            f"F1={f1:.4f} (PA={f1_pa:.4f}) | AUPRC={auprc:.4f} | Thr={th_val:.4f} "
            f"| AnomTrained={trained_on:.2%} | UpdRatio={update_ratio:.2%} | Sep={sep_gap:.2f}"
        )
        return row

    def save(self) -> pd.DataFrame:
        """Persist the rows to metrics.csv and return the file's whole table. The file belongs to a machine and model and is
        shared by every adapter's run, so a run replaces the rows it produced again (same scenario, threshold, model and
        seed) and keeps the rest: running CANDI after M2N2 adds to the table rather than overwriting it."""
        if not self.rows:
            return pd.DataFrame()
        new = pd.DataFrame(self.rows)
        df = new
        if self.metrics_file.exists():
            old = pd.read_csv(self.metrics_file)
            key = ["Scenario", "Threshold", "Model", "Seed"]
            replaced = old[key].astype(str).apply("|".join, axis=1).isin(new[key].astype(str).apply("|".join, axis=1))
            df = pd.concat([old[~replaced], new], ignore_index=True)
        df.to_csv(self.metrics_file, index=False)
        return df
