"""Shared helpers across model wrappers (SPEC.md §3)."""
from __future__ import annotations

import statistics

import numpy as np


def residual_normal_interval(
    point_pred: np.ndarray, residual_std: float, level: float
) -> tuple[np.ndarray, np.ndarray]:
    """Residual-based prediction interval under a stated normality
    assumption on the training residuals (SPEC.md §3) -- used by every
    linear-family model (naive, OLS, Ridge, Lasso). `level` is the nominal
    central coverage, e.g. 0.8 or 0.95. Uses the stdlib normal quantile
    function rather than scipy -- no need to pull in a heavier dependency
    for a single inverse-CDF lookup.
    """
    z = statistics.NormalDist().inv_cdf((1 + level) / 2)
    margin = z * residual_std
    return point_pred - margin, point_pred + margin
