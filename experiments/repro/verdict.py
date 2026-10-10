"""Pass/fail check for one reproduction run against a paper's reported numbers — the one
place `scratch/repro/paper_check.py` decides what counts as a match, so its M2N2 and CANDI
checks can't drift onto different tolerances.
"""
import pandas as pd

TOL = 0.05
# Only the threshold-free metrics decide; F1 and F1-PA depend on threshold sweeps the papers
# ran and that cannot be recovered (`2026-09-23-reproduction-checks-verify-the-ports`).
DECIDING = ("AUROC", "AUPRC")


def verdicts(df: pd.DataFrame, paper: pd.Series, machine: str, backbone: str, method: str,
             metrics: tuple, columns: list[str]) -> list[dict]:
    print(df[columns].to_string(index=False))
    rows = []
    for metric in metrics:
        ours = float(df[metric].iloc[0])
        gap = abs(ours - paper[metric])
        verdict = ("PASS" if gap <= TOL else f"OUTSIDE +/-{TOL}") if metric in DECIDING else "REPORTED"
        print(f"  {metric}: ours={ours:.4f} paper({backbone}+{method})={paper[metric]:.3f} "
              f"gap={gap:.4f}  [{verdict}]")
        rows.append({"machine": machine, "backbone": backbone, "method": method, "metric": metric,
                     "ours": ours, "paper": paper[metric], "gap": gap, "verdict": verdict})
    print()
    return rows
