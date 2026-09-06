"""Calibration metrics (SPEC.md §6): interval coverage and reliability-
diagram data across the nominal-level grid 50/60/70/80/90/95%.
"""
from __future__ import annotations

import numpy as np

LEVELS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    return float(((y_true >= lower) & (y_true <= upper)).mean())


def reliability_diagram_data(model, X, y_true, levels: list[float] = LEVELS) -> list[dict]:
    """For each nominal level, ask `model.predict_interval` for that level's
    bounds and report the empirical coverage actually achieved -- the data
    a reliability diagram plots nominal vs. actual (SPEC.md §6, §8).
    """
    points = []
    for level in levels:
        lower, upper = model.predict_interval(X, level)
        points.append({"nominal": level, "empirical": coverage(y_true, lower, upper)})
    return points
