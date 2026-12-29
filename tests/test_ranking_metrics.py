"""AUPRC is the trapezoid area under the PR curve, as M2N2 and CANDI report it.

sklearn's `average_precision_score` is a step-wise sum and gives 5/6 on this case; the
trapezoid gives 19/24, so the assertion tells the two apart.

Run: python tests/test_ranking_metrics.py
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from tsad.evaluation.metrics import ranking_metrics  # noqa: E402


def test_auprc_is_the_trapezoid_not_the_step_sum():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8])
    got = ranking_metrics(y, s)["AUPRC"]
    assert abs(got - 19 / 24) < 1e-9, f"AUPRC={got}, expected the trapezoid 19/24 (step-wise is 5/6)"


if __name__ == "__main__":
    test_auprc_is_the_trapezoid_not_the_step_sum()
    print("all ranking metric checks pass")
