"""The result collector: rows in, one printed line each, `metrics.csv` out."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiments.run_folder import read_metrics


INT_COLUMNS = ["TP", "FP", "FN", "TN", "TTA updates", "Recalibrations",
               "Refits applied (too low)", "Refits applied (too high)", "Refits refused (too low)",
               "Refits refused (too high)", "Refits skipped (too low)", "Refits skipped (too high)",
               "Stream units", "Stream anomalous units", "Update units", "Update anomalous units"]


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
        tta = f"+{row['TTA']}" if row.get("TTA", "None") != "None" else ""
        th_name = row.get("Threshold", "?")
        f1 = row.get("F1-score", 0.0)
        composite = row.get("Composite F-score", 0.0)
        auprc = row.get("AUPRC", 0.0) or 0.0
        th_val = row.get("Threshold value", 0.0)
        trained_on = row.get("Anomaly contamination", 0.0) or 0.0
        update_ratio = row.get("Update ratio", 0.0) or 0.0
        print(
            f"  - [{model}][{scenario}{tta} | {th_name}] "
            f"F1={f1:.4f} | Composite F-score={composite:.4f} | AUPRC={auprc:.4f} | Threshold={th_val:.4f} "
            f"| Anomaly contamination={trained_on:.2%} | Update ratio={update_ratio:.2%}"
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
            old = read_metrics(self.metrics_file)
            key = ["Scenario", "TTA", "Threshold", "Model", "Seed"]
            replaced = old[key].astype(str).apply("|".join, axis=1).isin(new[key].astype(str).apply("|".join, axis=1))
            df = pd.concat([old[~replaced], new], ignore_index=True)
        for col in INT_COLUMNS:
            if col in df:
                df[col] = df[col].round().astype("Int64")   # a count is written as 2, not 2.0; a cell that has none stays empty
        df.to_csv(self.metrics_file, index=False)
        return df
