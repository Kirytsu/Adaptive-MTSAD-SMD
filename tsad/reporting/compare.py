"""The thesis's scenario comparisons on the per-machine rows of `metrics.csv`.

A comparison sets one cell (scenario, adapter, threshold) of one model against its comparator cell, machine by machine:

    delta_m = M(cell) - M(comparator)        for a metric where higher is better
    delta_m = M(comparator) - M(cell)        for FPR and the detection delays

so delta_m > 0 always means the cell did better. Each comparison is summed up over the machines as the median delta_m,
the machines with delta_m > 0, < 0 and = 0, the mean and the standard deviation (Alves et al. 2026 report the last two),
and, for the confirmatory metric only, a two-sided Wilcoxon signed-rank test with the machines as the samples. Machines
with delta_m = 0 or an undefined delta_m (a delay with nothing detected) are left out of the test, and its n is
reported. The p values are Holm-corrected within each research question (RQ), eight comparisons each.

    RQ 1  S2 (M2N2, CANDI) against S1 at the same static threshold (q95, POT), MLP and USAD
    RQ 3  S3 (DSPOT, R-DSPOT) against S1 at POT, every model
    RQ 4  S4 (M2N2, CANDI; DSPOT, R-DSPOT) against S2 at POT, MLP and USAD

The supporting comparisons are descriptive (no test): the gate's share of RQ 4,
    delta_gate_m = delta_m(S4, S2 at POT) - delta_m(S3, S1 at POT)
at the same model and dynamic threshold, S4 against S3, and R-DSPOT against DSPOT on S3.

Everything here reads a results table and returns one; loading the runs and writing the tables is
`tools/thesis_tables.py`'s.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PRIMARY = "Composite F-score"   # F1c-PA: point precision with point-adjusted recall
LOWER_IS_BETTER = {"FPR", "Detection delay (min)", "Relative detection delay"}
ORACLE_LABELS = ("Best F1", "Oracle threshold")   # the S1 ceiling's Threshold value, older and newer runs

STATIC_MODELS = ["PCA", "Isolation Forest"]
ADAPTIVE_MODELS = ["MLP", "USAD"]
ALL_MODELS = STATIC_MODELS + ADAPTIVE_MODELS
ADAPTERS = ["M2N2", "CANDI"]
STATIC = ["q95", "POT"]
DYNAMIC = ["DSPOT", "R-DSPOT"]

ADAPTATION_RATIOS = ["Update ratio", "Anomaly contamination", "Update anomaly share", "Stream anomaly share",
                     "Normal update ratio"]
REFIT_COLUMNS = ["Refits applied (too low)", "Refits applied (too high)", "Refits refused (too low)",
                 "Refits refused (too high)", "Refits skipped (too low)", "Refits skipped (too high)"]
COST_COLUMNS = ["Train time (s)", "Validation time (s)", "Inference time (ms/timestep)", "TTA time (ms/timestep)",
                "Threshold update time (us/timestep)", "Recalibration time (s)"]


@dataclass(frozen=True)
class Cell:
    scenario: str
    tta: str
    threshold: str

    def __str__(self) -> str:
        adapter = "" if self.tta == "None" else f"+{self.tta}"
        return f"{self.scenario}{adapter} {self.threshold}"


@dataclass(frozen=True)
class Comparison:
    group: str        # "RQ 1", "RQ 3", "RQ 4", or a supporting comparison's name
    model: str
    cell: Cell
    base: Cell

    def describe(self) -> dict:
        return {"Group": self.group, "Model": self.model, "TTA": self.cell.tta, "Threshold": self.cell.threshold,
                "Cell": str(self.cell), "Comparator": str(self.base)}


def confirmatory() -> list[Comparison]:
    """The 24 comparisons that answer RQ 1, 3 and 4, in the order the thesis tables list them."""
    rq1 = [Comparison("RQ 1", m, Cell("S2", a, t), Cell("S1", "None", t))
           for m in ADAPTIVE_MODELS for a in ADAPTERS for t in STATIC]
    rq3 = [Comparison("RQ 3", m, Cell("S3", "None", t), Cell("S1", "None", "POT"))
           for m in ALL_MODELS for t in DYNAMIC]
    rq4 = [Comparison("RQ 4", m, Cell("S4", a, t), Cell("S2", a, "POT"))
           for m in ADAPTIVE_MODELS for a in ADAPTERS for t in DYNAMIC]
    return rq1 + rq3 + rq4


def s4_against_s3() -> list[Comparison]:
    return [Comparison("S4 vs S3", m, Cell("S4", a, t), Cell("S3", "None", t))
            for m in ADAPTIVE_MODELS for a in ADAPTERS for t in DYNAMIC]


def rdspot_against_dspot() -> list[Comparison]:
    return [Comparison("R-DSPOT vs DSPOT", m, Cell("S3", "None", "R-DSPOT"), Cell("S3", "None", "DSPOT"))
            for m in ALL_MODELS]


# -- the per-machine values ---------------------------------------------------------------------------------------------
def cell_values(df: pd.DataFrame, model: str, cell: Cell, column: str) -> pd.Series:
    """One cell's `column`, indexed by (Machine, Seed). A cell with two rows for the same machine and seed is an error:
    a rerun replaces its rows in `metrics.csv`, so a duplicate means two runs were mixed."""
    labels = ORACLE_LABELS if cell.threshold in ORACLE_LABELS else (cell.threshold,)
    rows = df[(df["Model"] == model) & (df["Scenario"] == cell.scenario) & (df["TTA"].astype(str) == cell.tta)
              & (df["Threshold"].isin(labels))]
    key = ["Machine", "Seed"]
    if rows.duplicated(key).any():
        raise ValueError(f"{model} {cell}: more than one row per machine and seed")
    return rows.set_index(key)[column].astype(float)


def deltas(df: pd.DataFrame, comparison: Comparison, metric: str = PRIMARY) -> pd.Series:
    """delta_m of `metric` for every (machine, seed) that has both cells; NaN where either value is NaN."""
    cell = cell_values(df, comparison.model, comparison.cell, metric)
    base = cell_values(df, comparison.model, comparison.base, metric)
    cell, base = cell.align(base, join="inner")
    return (base - cell) if metric in LOWER_IS_BETTER else (cell - base)


def gate_deltas(df: pd.DataFrame, model: str, tta: str, threshold: str, metric: str = PRIMARY) -> pd.Series:
    """delta_gate_m = delta_m(S4, S2 at POT) - delta_m(S3, S1 at POT), at one model and dynamic threshold."""
    s4 = deltas(df, Comparison("", model, Cell("S4", tta, threshold), Cell("S2", tta, "POT")), metric)
    s3 = deltas(df, Comparison("", model, Cell("S3", "None", threshold), Cell("S1", "None", "POT")), metric)
    s4, s3 = s4.align(s3, join="inner")
    return s4 - s3


# -- summaries ----------------------------------------------------------------------------------------------------------
def summarize(d: pd.Series, test: bool = False) -> dict:
    """The median, the sign counts, the mean and standard deviation of `d`, and, with `test`, the two-sided Wilcoxon
    signed-rank test on the machines whose delta is defined and not zero (n is theirs)."""
    d = d.astype(float)
    defined = d[np.isfinite(d)]
    nonzero = defined[defined != 0]
    out = {
        "Median": float(defined.median()) if len(defined) else np.nan,
        "n > 0": int((defined > 0).sum()), "n < 0": int((defined < 0).sum()), "n = 0": int((defined == 0).sum()),
        "Mean": float(defined.mean()) if len(defined) else np.nan,
        "SD": float(defined.std(ddof=1)) if len(defined) > 1 else np.nan,
        "Machines": int(len(defined)),
    }
    if test:
        out["n"] = int(len(nonzero))
        out["p"] = float(wilcoxon(nonzero.to_numpy(), alternative="two-sided").pvalue) if len(nonzero) else np.nan
    return out


def holm(p) -> np.ndarray:
    """Holm's step-down adjustment of the p values in `p`; NaN entries stay NaN and are not counted."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    idx = np.flatnonzero(np.isfinite(p))
    order = idx[np.argsort(p[idx], kind="stable")]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def _at(df: pd.DataFrame, seed: int | None) -> pd.DataFrame:
    return df if seed is None else df[df["Seed"].astype(int) == int(seed)]


def comparison_table(df: pd.DataFrame, comparisons: list[Comparison], metric: str = PRIMARY,
                     test: bool | None = None, seed: int | None = None) -> pd.DataFrame:
    """One row per comparison at one seed. The test runs for the confirmatory metric unless `test` says otherwise, and
    its p values are Holm-corrected within each group."""
    test = (metric == PRIMARY) if test is None else test
    data = _at(df, seed)
    rows = [{**c.describe(), "Metric": metric, **summarize(deltas(data, c, metric), test)} for c in comparisons]
    table = pd.DataFrame(rows)
    if test:
        table["p Holm"] = np.nan
        for _, part in table.groupby("Group", sort=False):
            table.loc[part.index, "p Holm"] = holm(part["p"])
    return table


def subgroup_table(df: pd.DataFrame, comparisons: list[Comparison], shifted: pd.Series, metric: str = PRIMARY,
                   seed: int | None = None) -> pd.DataFrame:
    """The deltas split by the machine's score-shift status (`shifted`, a bool per machine), summed up without a test:
    a test that is significant in one group and not in the other does not show the groups differ."""
    data = _at(df, seed)
    rows = []
    for c in comparisons:
        d = deltas(data, c, metric)
        status = d.index.get_level_values("Machine").map(shifted)
        for label, flag in (("Score shift", True), ("No score shift", False)):
            rows.append({**c.describe(), "Metric": metric, "Subgroup": label,
                         **summarize(d[np.asarray(status == flag)])})
    return pd.DataFrame(rows)


def gate_table(df: pd.DataFrame, metric: str = PRIMARY, seed: int | None = None) -> pd.DataFrame:
    """delta_gate and S4 against S3 for every adaptive model, adapter and dynamic threshold, without a test."""
    data = _at(df, seed)
    rows = []
    for c in s4_against_s3():
        gate = summarize(gate_deltas(data, c.model, c.cell.tta, c.cell.threshold, metric))
        s4_s3 = summarize(deltas(data, c, metric))
        rows.append({"Model": c.model, "TTA": c.cell.tta, "Threshold": c.cell.threshold, "Metric": metric,
                     **{f"Gate {k}": v for k, v in gate.items()}, **{f"S4-S3 {k}": v for k, v in s4_s3.items()}})
    return pd.DataFrame(rows)


def rdspot_table(df: pd.DataFrame, metric: str = PRIMARY, seed: int | None = None) -> pd.DataFrame:
    """R-DSPOT against DSPOT on S3 per model, with every refit attempt R-DSPOT made summed over the machines."""
    data = _at(df, seed)
    rows = []
    for c in rdspot_against_dspot():
        refits = {col: int(np.nansum(cell_values(data, c.model, c.cell, col)))
                  for col in REFIT_COLUMNS if col in data}
        rows.append({**c.describe(), "Metric": metric, **summarize(deltas(data, c, metric)), **refits})
    return pd.DataFrame(rows)


def cells_table(df: pd.DataFrame, columns: list[str], cells: list[tuple[str, Cell]], seed: int | None = None,
                stat: str = "median") -> pd.DataFrame:
    """`stat` over the machines of `columns` for each (model, cell)."""
    data = _at(df, seed)
    rows = []
    for model, cell in cells:
        values = {col: cell_values(data, model, cell, col) for col in columns if col in data}
        rows.append({"Model": model, "Scenario": cell.scenario, "TTA": cell.tta, "Threshold": cell.threshold,
                     **{col: float(getattr(v, stat)()) for col, v in values.items()},
                     "Machines": max((int(v.notna().sum()) for v in values.values()), default=0)})
    return pd.DataFrame(rows)


def adaptation_cells() -> list[tuple[str, Cell]]:
    return ([(m, Cell("S2", a, t)) for m in ADAPTIVE_MODELS for a in ADAPTERS for t in STATIC]
            + [(m, Cell("S4", a, t)) for m in ADAPTIVE_MODELS for a in ADAPTERS for t in DYNAMIC])


def s1_cells() -> list[tuple[str, Cell]]:
    return [(m, Cell("S1", "None", t)) for m in ALL_MODELS for t in STATIC + [ORACLE_LABELS[0]]]


def every_cell() -> list[tuple[str, Cell]]:
    """Every cell the thesis runs, model by model."""
    out = []
    for m in ALL_MODELS:
        out += [(m, Cell("S1", "None", t)) for t in STATIC] + [(m, Cell("S3", "None", t)) for t in DYNAMIC]
        if m in ADAPTIVE_MODELS:
            out += [(m, Cell("S2", a, t)) for a in ADAPTERS for t in STATIC]
            out += [(m, Cell("S4", a, t)) for a in ADAPTERS for t in DYNAMIC]
    return out


# -- seeds and the shift machines --------------------------------------------------------------------------------------
def seed_table(df: pd.DataFrame, comparisons: list[Comparison], machines: list[str], main_seed: int,
               metric: str = PRIMARY) -> pd.DataFrame:
    """For each comparison and machine: delta_m at `main_seed`, its minimum and maximum over the seeds that ran, and k,
    the seeds whose delta_m has the sign it has at `main_seed` (zero is a sign of its own). Stable: k equals the seeds."""
    rows = []
    for c in comparisons:
        d = deltas(df, c, metric)
        for machine in machines:
            if machine not in d.index.get_level_values("Machine"):
                continue
            per_seed = d.xs(machine, level="Machine").sort_index()
            main = per_seed.get(main_seed, np.nan)
            k = int((np.sign(per_seed) == np.sign(main)).sum()) if np.isfinite(main) else 0
            rows.append({**c.describe(), "Metric": metric, "Machine": machine, "Delta main seed": float(main),
                         "Min": float(per_seed.min()), "Max": float(per_seed.max()), "k": k,
                         "Seeds": int(per_seed.notna().sum()), "Stable": bool(k == len(per_seed) and np.isfinite(main))})
    return pd.DataFrame(rows)


def seed_range_table(df: pd.DataFrame, machines: list[str], cell: Cell = Cell("S1", "None", "POT"),
                     models: list[str] = ("Isolation Forest", "MLP", "USAD"), metric: str = PRIMARY) -> pd.DataFrame:
    """The minimum and maximum of `metric` over the seeds at one cell, per model and machine."""
    rows = []
    for model in models:
        v = cell_values(df, model, cell, metric)
        for machine in machines:
            if machine not in v.index.get_level_values("Machine"):
                continue
            s = v.xs(machine, level="Machine")
            rows.append({"Model": model, "Cell": str(cell), "Metric": metric, "Machine": machine,
                         "Min": float(s.min()), "Max": float(s.max()), "Seeds": int(s.notna().sum())})
    return pd.DataFrame(rows)


def machine_table(df: pd.DataFrame, comparisons: list[Comparison], machines: list[str], seed: int,
                  metric: str = PRIMARY) -> pd.DataFrame:
    """delta_m of every comparison at one seed, one column per machine."""
    data = _at(df, seed)
    rows = []
    for c in comparisons:
        d = deltas(data, c, metric).droplevel("Seed")
        rows.append({**c.describe(), "Metric": metric, **{m: float(d.get(m, np.nan)) for m in machines}})
    return pd.DataFrame(rows)


def machine_details(df: pd.DataFrame, machines: list[str], seed: int) -> pd.DataFrame:
    """The adapting cells' ratios and R-DSPOT's refits on each machine at one seed, one row per machine and cell."""
    data = _at(df, seed)
    data = data[data["Machine"].isin(machines)]
    keep = ["Machine", "Model", "Scenario", "TTA", "Threshold", PRIMARY] + [
        c for c in ADAPTATION_RATIOS + REFIT_COLUMNS if c in data]
    cells = {(m, c.scenario, c.tta, c.threshold) for m, c in every_cell()}
    rows = data[[tuple(r) in cells for r in data[["Model", "Scenario", "TTA", "Threshold"]].astype(str).to_numpy()]]
    return rows[keep].sort_values(["Machine", "Model", "Scenario", "TTA", "Threshold"]).reset_index(drop=True)


def shift_status(index: pd.DataFrame) -> pd.DataFrame:
    """The per-machine shift labels from `tools/shift_figures.py`'s `index.csv`: the input (feature) shift, the score
    shift of PCA, the MLP and USAD (Isolation Forest's score saturates and is not screened), the score shift of the
    machine (any of the three), and the label that crosses the two."""
    score_cols = [c for c in ("PCA shifted", "MLP shifted", "USAD shifted") if c in index]
    out = index[["machine", "input_shift", *score_cols, "direction"]].copy()
    flag = lambda s: s.astype(str).str.lower().eq("true")
    out["input_shift"] = flag(out["input_shift"])
    for c in score_cols:
        out[c] = flag(out[c])
    out["score_shift"] = out[score_cols].any(axis=1)
    out["label"] = np.select(
        [out["input_shift"] & out["score_shift"], out["score_shift"], out["input_shift"]],
        ["input and score shift", "score shift only", "input shift only"], default="neither")
    return out.rename(columns={"machine": "Machine"})
