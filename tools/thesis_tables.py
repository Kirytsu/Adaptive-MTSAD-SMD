"""The thesis's result tables from a finished run, one CSV each (Bab 4), into `runs/<run-group>/analysis/`.

Reads every `runs/<run-group>/seed<N>/SMD/<machine>/<model>/metrics.csv`. The tables on all 28 machines are at
`--main-seed`; the seed check reads every seed on the `--check-machines`. `--shift-index` is `tools/shift_figures.py`'s
`index.csv` on the same run's S1 scores: it labels each machine's score shift (the RQ 1 subgroups) and is written out as
the shift-status table. Without it those two tables are skipped.

    s1_baseline.csv          median F1c-PA of S1 at q95, POT and the oracle threshold, per model
    rq1.csv, rq3.csv, rq4.csv the confirmatory comparisons: median, signs, mean, SD, Wilcoxon n and p, Holm p
    rq1_support.csv ...      the supporting metrics of each RQ, the same summary without a test
    rq1_subgroups.csv        RQ 1's deltas split by score shift, without a test
    adaptation.csv           median adaptation ratios of S2 and S4 (RQ 2)
    rdspot_vs_dspot.csv      R-DSPOT against DSPOT on S3, with R-DSPOT's refits summed over the machines
    gate.csv                 delta_gate (the gate's share of RQ 4) and S4 against S3
    cost.csv                 median time columns over the machines, per cell
    seed_deltas.csv          per check machine and comparison: delta at the main seed, min, max, k of the seeds
    seed_s1_range.csv        min and max F1c-PA of S1 at POT over the seeds, per model and check machine
    shift_machines.csv       delta of every comparison on each check machine at the main seed
    shift_machine_details.csv the check machines' adaptation ratios and refits at the main seed
    shift_status.csv         per-machine feature and score shift (from --shift-index)
    all_metrics.csv          every row of every metrics.csv (the per-machine appendix)

Run: python tools/thesis_tables.py --run-group thesis_final --main-seed 2023 --shift-index runs/<shift group>/index.csv
"""
import argparse
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from tsad.config import RUNS_DIR  # noqa: E402
from experiments.run_folder import read_metrics  # noqa: E402
from tsad.reporting import compare as cmp  # noqa: E402

CHECK_MACHINES = ["1-1", "1-3", "1-8", "2-7"]   # the four machines of Gambar 3.2 and 3.3, one per kind of feature shift
SUPPORT = {   # Tabel 3.11: the supporting metrics of each RQ
    "RQ 1": ["F1-score", "FPR", "AUPRC"],
    "RQ 3": ["F1-score", "FPR", "Event recall", "Detection delay (min)"],
    "RQ 4": ["F1-score", "FPR", "AUPRC", "Event recall", "Detection delay (min)"],
}


def load(run_group: str) -> pd.DataFrame:
    files = sorted((RUNS_DIR / run_group).glob("seed*/*/*/*/metrics.csv"))
    if not files:
        raise SystemExit(f"no metrics.csv under {RUNS_DIR / run_group}")
    df = pd.concat([read_metrics(f) for f in files], ignore_index=True)
    df["Seed"] = df["Seed"].astype(int)
    df["Machine"] = df["Machine"].astype(str)
    print(f"read {len(files)} metrics.csv, {len(df)} rows, seeds {sorted(int(s) for s in df['Seed'].unique())}")
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-group", default="thesis_final")
    p.add_argument("--main-seed", type=int, default=2023)
    p.add_argument("--check-machines", default=",".join(CHECK_MACHINES))
    p.add_argument("--shift-index", default=None, help="tools/shift_figures.py's index.csv for this run")
    p.add_argument("--out", default=None, help="default: runs/<run-group>/analysis")
    args = p.parse_args()

    df = load(args.run_group)
    out = pathlib.Path(args.out) if args.out else RUNS_DIR / args.run_group / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    seed, machines = args.main_seed, args.check_machines.split(",")
    write = lambda table, name: (table.to_csv(out / name, index=False), print("wrote", out / name))

    comparisons = cmp.confirmatory()
    by_group = {g: [c for c in comparisons if c.group == g] for g in ("RQ 1", "RQ 3", "RQ 4")}

    write(df, "all_metrics.csv")
    write(cmp.cells_table(df, [cmp.PRIMARY], cmp.s1_cells(), seed=seed), "s1_baseline.csv")
    for group, part in by_group.items():
        tag = group.replace(" ", "").lower()
        write(cmp.comparison_table(df, part, seed=seed), f"{tag}.csv")
        write(pd.concat([cmp.comparison_table(df, part, metric=m, seed=seed) for m in SUPPORT[group]],
                        ignore_index=True), f"{tag}_support.csv")
    write(cmp.cells_table(df, cmp.ADAPTATION_RATIOS, cmp.adaptation_cells(), seed=seed), "adaptation.csv")
    write(cmp.rdspot_table(df, seed=seed), "rdspot_vs_dspot.csv")
    write(cmp.gate_table(df, seed=seed), "gate.csv")
    write(cmp.cells_table(df, cmp.COST_COLUMNS, cmp.every_cell(), seed=seed), "cost.csv")

    seeds = sorted(df["Seed"].unique())
    if len(seeds) > 1:
        seed_comparisons = [c for c in comparisons if c.model != "PCA"]   # PCA draws no random numbers
        write(cmp.seed_table(df, seed_comparisons, machines, seed), "seed_deltas.csv")
        write(cmp.seed_range_table(df, machines), "seed_s1_range.csv")
    else:
        print(f"one seed only ({seeds}): seed tables skipped")
    write(cmp.machine_table(df, comparisons, machines, seed), "shift_machines.csv")
    write(cmp.machine_details(df, machines, seed), "shift_machine_details.csv")

    if args.shift_index:
        status = cmp.shift_status(pd.read_csv(args.shift_index, dtype={"machine": str}))
        write(status, "shift_status.csv")
        shifted = status.set_index("Machine")["score_shift"]
        write(cmp.subgroup_table(df, by_group["RQ 1"], shifted, seed=seed), "rq1_subgroups.csv")
    else:
        print("no --shift-index: shift_status.csv and rq1_subgroups.csv skipped")


if __name__ == "__main__":
    main()
