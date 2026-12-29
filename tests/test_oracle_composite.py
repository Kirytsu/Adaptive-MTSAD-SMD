"""The oracle threshold maximises the composite F-score (point precision, point-adjusted recall):
checked against a brute-force search over every candidate threshold.

Run: python tests/test_oracle_composite.py
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from tsad.thresholds.oracle import search_best_f1  # noqa: E402

SEGMENTS = [(100, 180), (900, 905), (2000, 2300), (2500, 2510)]


def _composite(scores, labels, th):
    flagged = scores >= th
    precision = (flagged & (labels == 1)).sum() / max(flagged.sum(), 1)
    recall_pa = sum(b - a for a, b in SEGMENTS if flagged[a:b].any()) / labels.sum()
    return 2 * precision * recall_pa / (precision + recall_pa + 1e-12)


def test_matches_brute_force():
    for seed in range(5):
        rng = np.random.default_rng(seed)
        scores, labels = rng.standard_exponential(3000), np.zeros(3000, dtype=int)
        for a, b in SEGMENTS:
            labels[a:b] = 1
            scores[a:b] += rng.random(b - a) * 1.5
        best = max(np.unique(scores), key=lambda th: _composite(scores, labels, th))
        got = _composite(scores, labels, search_best_f1(scores, labels, 0.01))
        assert abs(got - _composite(scores, labels, best)) < 1e-9, (seed, got)


if __name__ == "__main__":
    test_matches_brute_force()
    print("PASS test_oracle_composite")
