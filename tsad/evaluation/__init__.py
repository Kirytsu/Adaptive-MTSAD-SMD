"""Evaluation: the metric functions, the row assembler, and score post-processing.

    metrics.py         pure functions of labels, predictions and scores
    evaluator.py       one scenario result -> one row of metrics.csv
    postprocessing.py  orientation and optional normalisation of raw scores
"""
from .evaluator import Evaluator
from .metrics import (
    classification_metrics,
    debug_metrics,
    event_metrics,
    point_adjustment,
    ranking_metrics,
    separation,
)
from .postprocessing import ScoreProcessor

__all__ = [
    "Evaluator", "ScoreProcessor", "classification_metrics", "debug_metrics",
    "event_metrics", "point_adjustment", "ranking_metrics", "separation",
]
