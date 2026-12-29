"""Fuzz `tsad.evaluation.metrics` against plain-numpy implementations written from the
definitions: OmniAnomaly's `adjust_predicts` for point adjustment, Mann-Whitney for AUROC,
the trapezoid for AUPRC, a segment scan for event recall and delay.

The oracles below (`prf`, `omni_pa`, `auroc`, `ap`, `events`) are also what
`tools/verify_saved_runs.py` recomputes saved runs with.

Run: python tests/test_metrics_against_numpy.py
"""
import pathlib
import sys

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from tsad.evaluation.metrics import (  # noqa: E402
    classification_metrics, ranking_metrics,
)


def prf(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return pr, rc, f1, tp, fp, fn, tn


def omni_pa(y, p):
    """OmniAnomaly `adjust_predicts` (reference/OmniAnomaly/omni_anomaly/eval_methods.py:25-66).

    One deliberate difference: the reference's backward fill is `range(i, 0, -1)`, which never
    reaches index 0, so a segment starting at the first timestep is left one point short. The
    pipeline fills the whole segment, so the oracle does too (`range(i, -1, -1)`).
    """
    predict = p.astype(bool).copy(); actual = y > 0.1
    state = False
    for i in range(len(y)):
        if actual[i] and predict[i] and not state:
            state = True
            for j in range(i, -1, -1):
                if not actual[j]:
                    break
                predict[j] = True
        elif not actual[i]:
            state = False
        if state:
            predict[i] = True
    return predict.astype(int)


def auroc(y, s):
    r = rankdata(s)
    n1 = int((y == 1).sum()); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ap(y, s):
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    last = np.r_[np.diff(ss) != 0, True]                 # one point per distinct threshold
    tp, fp = tp[last], fp[last]
    prec = tp / (tp + fp); rec = tp / y.sum()
    x, yv = np.r_[0.0, rec], np.r_[1.0, prec]          # trapezoid, as M2N2/CANDI report AUPRC
    return float(np.sum(np.diff(x) * (yv[1:] + yv[:-1]) / 2))


def events(y, p):
    segs, i, n = [], 0, len(y)
    while i < n:
        if y[i] == 1:
            j = i
            while j < n and y[j] == 1:
                j += 1
            segs.append((i, j)); i = j
        else:
            i += 1
    delays = [int(np.flatnonzero(p[a:b] == 1)[0]) for a, b in segs if p[a:b].any()]
    return (len(delays) / len(segs), float(np.mean(delays)) if delays else float("nan")) if segs else (1.0, float("nan"))


bad = []


def check(name, got, want, tol=1e-9):
    ok = (np.isnan(got) and np.isnan(want)) or abs(got - want) <= tol
    if not ok:
        bad.append((name, got, want))


def test_metrics_match_independent_numpy_implementations():
    rng = np.random.default_rng(0)
    for trial in range(400):
        n = int(rng.integers(30, 400))
        y = np.zeros(n, dtype=int)
        for _ in range(int(rng.integers(0, 5))):            # 0..4 anomaly segments
            a = int(rng.integers(0, n - 1)); y[a:a + int(rng.integers(1, 30))] = 1
        p = (rng.random(n) < rng.choice([0.0, 0.05, 0.3, 0.9, 1.0])).astype(int)
        s = np.round(rng.random(n), int(rng.choice([1, 3, 8]))) + 0.5 * y * rng.random()   # ties + signal
        c = classification_metrics(y, p)
        pr, rc, f1, tp, fp, fn, tn = prf(y, p)
        for k, v in [("Precision", pr), ("Recall", rc), ("F1", f1), ("TP", tp), ("FP", fp), ("FN", fn), ("TN", tn)]:
            check(f"{k} t{trial}", c[k], v)
        pa = omni_pa(y, p); ppr, prc, pf1, *_ = prf(y, pa)
        check(f"Recall_PA t{trial}", c["Recall_PA"], prc)
        er, dl = events(y, p)
        check(f"Event_Recall t{trial}", c["Event_Recall"], er); check(f"Avg_Delay t{trial}", c["Avg_Delay"], dl)
        hm = lambda a, b: 2 * a * b / (a + b) if a + b else 0.0
        check(f"F1_c_PA t{trial}", c["F1_c_PA"], hm(pr, prc))
        if 0 < y.sum() < n:
            r = ranking_metrics(y, s)
            check(f"AUROC t{trial}", r["AUROC"], auroc(y, s), 1e-6); check(f"AUPRC t{trial}", r["AUPRC"], ap(y, s), 1e-6)
    assert not bad, f"{len(bad)} mismatches, first: {bad[:5]}"


if __name__ == "__main__":
    test_metrics_match_independent_numpy_implementations()
    print("metrics match the independent implementations on 400 random cases")
