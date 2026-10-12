"""Pass/fail for one reproduction run against the CANDI paper's reported numbers: the one place
`scratch/repro/candi_check.py` decides what counts as a match.

AUROC and AUPRC decide, within the wider of 0.05 or the paper's standard deviation (Table 7; only
CANDI's is nonzero). F1 is reported, and marked unreliable where the paper's own cell is (SMD_1-7 at
alpha 0.5 and 1)."""
import pandas as pd

TOL = 0.05   # the floor; a cell is also allowed the paper's own standard deviation when that is wider
# AUROC and AUPRC are threshold-free and decide. F1 is reported beside the paper's value: CANDI
# takes it at one percentile of the validation scores (`reference/CANDI/threshold.py:32`), which
# moves with the calibration split and the seed.
DECIDING = ("AUROC", "AUPRC")


def verdicts(df: pd.DataFrame, paper: pd.Series, machine: str, backbone: str, method: str,
             metrics: tuple, columns: list[str]) -> list[dict]:
    print(df[columns].to_string(index=False))
    rows = []
    for metric in metrics:
        ours = float(df[metric].iloc[0])
        gap = abs(ours - paper[metric])
        tol = max(TOL, float(paper.get(f"{metric}_std", 0.0)))
        if metric in DECIDING:
            verdict = "PASS" if gap <= tol else f"OUTSIDE +/-{tol:.3f}"
        elif not paper.get(f"{metric}_reliable", True):
            verdict = "UNRELIABLE (the paper's own cell is inconsistent)"
        else:
            verdict = "REPORTED"
        print(f"  {metric}: ours={ours:.4f} paper({backbone}+{method})={paper[metric]:.3f} "
              f"gap={gap:.4f}  [{verdict}]")
        rows.append({"machine": machine, "backbone": backbone, "method": method, "metric": metric,
                     "ours": ours, "paper": paper[metric], "gap": gap, "verdict": verdict})
    print()
    return rows
