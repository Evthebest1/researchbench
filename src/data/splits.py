"""Time-aware splitting (SPEC.md §4). Never random/shuffled k-fold --
expanding-window walk-forward only, with calendar-meaningful boundaries
computed from the actual pulled date range, not hardcoded in advance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def final_test_split(
    index: pd.DatetimeIndex, min_frac: float = 0.15, max_frac: float = 0.20
) -> tuple[pd.Timestamp, float]:
    """Reserve the most recent calendar-year-aligned block as the final,
    untouched test set (SPEC.md §4). Tries every Jan-1 boundary and picks
    the one whose resulting test fraction is closest to the midpoint of
    [min_frac, max_frac] -- lands inside the target range for any
    reasonably long series, and degrades gracefully (closest available) for
    a short one like macro instead of raising.

    Returns (split_timestamp, achieved_fraction). Everything with
    index >= split_timestamp is the final test set.
    """
    years = sorted(index.year.unique())
    if len(years) < 2:
        raise ValueError("need at least two calendar years to hold out a final test block")

    n = len(index)
    target = (min_frac + max_frac) / 2

    candidates = []
    for year in years[1:]:
        boundary = pd.Timestamp(year=year, month=1, day=1)
        frac = (index >= boundary).sum() / n
        candidates.append((boundary, frac))

    return min(candidates, key=lambda bf: abs(bf[1] - target))


def walk_forward_folds(
    index: pd.DatetimeIndex, step: pd.DateOffset, min_train_frac: float = 0.5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window walk-forward folds over `index` (already restricted
    to the pre-final-test portion, e.g. train_val.index). The first
    `min_train_frac` of rows form the minimum initial training window; each
    subsequent fold extends training by one `step` (1 year for finance/
    energy, 5 years for macro, per SPEC.md §4) and validates on the next
    `step`.

    Returns a list of (train_positions, val_positions) integer-position
    arrays, oldest fold first -- directly usable as sklearn's `cv=`.
    """
    n = len(index)
    if n == 0:
        return []

    min_train_end = index[int(n * min_train_frac) - 1]

    folds = []
    cursor = min_train_end
    end = index[-1]
    while cursor < end:
        val_end = cursor + step
        train_mask = index <= cursor
        val_mask = (index > cursor) & (index <= val_end)
        if val_mask.sum() == 0:
            break
        folds.append((np.flatnonzero(train_mask), np.flatnonzero(val_mask)))
        cursor = val_end

    return folds
