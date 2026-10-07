def print_results_table(df):
    """Prints a formatted table of experiment results — one row per (machine, seed,
    scenario, model, threshold). Contamination/update ratio/separation are the
    diagnostics that explain a row without being part of the claim
    (`tsad/evaluation/metrics.py`'s `debug_metrics`), not just something in the CSV."""
    if df.empty:
        print("No results to display.")
        return
    cols = ["Scenario", "Model", "Threshold_Type", "Threshold", "Seed", "F1", "F1_PA",
            "Event_Recall", "Avg_Delay", "AUPRC", "AUROC", "TTA_Contamination",
            "Update_Ratio", "Sep_Gap", "Dataset", "Machine"]
    present = [c for c in cols if c in df.columns]
    display_df = df[present] if present else df
    try:
        from tabulate import tabulate
        print(tabulate(display_df, headers='keys', tablefmt='psql', showindex=False))
    except ModuleNotFoundError:
        print(display_df.to_string(index=False))


def print_aggregate_tables(df):
    """The three aggregations `2026-09-21-metrics-aggregation-and-the-oracle-row` asks
    for, printed after the per-machine table (`tsad/reporting/aggregate.py`)."""
    from tsad.reporting.aggregate import aggregate_results

    aggregated = aggregate_results(df)
    titles = {
        "simple": "SIMPLE (every machine/seed row is one sample)",
        "macro": "MACRO (every machine counts once, averaged over its own seeds first)",
        "micro": "MICRO (pooled confusion counts; F1_PA and AUROC/AUPRC have no micro form)",
    }
    for key, title in titles.items():
        table = aggregated[key]
        print(f"\n--- {title} ---")
        if table.empty:
            print("No rows to aggregate.")
            continue
        try:
            from tabulate import tabulate
            print(tabulate(table, headers='keys', tablefmt='psql', showindex=False,
                            floatfmt=".4f"))
        except ModuleNotFoundError:
            print(table.to_string(index=False))


def print_summary(df) -> None:
    """The end-of-run summary: per-row results, then the three aggregations. `df` is the
    concatenation of every `run_experiment` call in the sweep (empty if none succeeded)."""
    if df.empty:
        print("\n[!] No experiments were successfully executed.")
        return
    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)
    print_results_table(df)
    print("\n" + "=" * 60)
    print("AGGREGATION")
    print("=" * 60)
    print_aggregate_tables(df)
    print("\nAll detailed metrics and plots are saved in their respective /runs subfolders.")
