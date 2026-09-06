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


def distribution_shift_split(dataset: str, index: pd.DatetimeIndex) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The dedicated distribution-shift split (SPEC.md §4) -- a fixed,
    deliberately chosen regime-change window, separate from the walk-forward
    folds and from `final_test_split`. Returns (test_start, test_end);
    everything before test_start is train, [test_start, test_end) is test.

    Finance and macro get spec-mandated exact dates (the 2020 COVID shock,
    the post-pandemic inflation surge).

    Energy's window was picked by inspecting the real pulled PJME demand
    series (2002-01 to 2018-08, SPEC.md §4): unlike finance/macro, this
    series predates COVID and shows no comparably sharp regime break --
    annual mean/std and daily-%-change volatility are nearly flat
    throughout (mean ~776k in 2002-2013 vs. ~748k in the final 2016-2018
    holdout, a mild secular decline, not a shock). Absent a sharper
    candidate, the window used is the block between the ~70%-of-series
    training mark and `final_test_split`'s untouched holdout boundary
    (2014-01-01 to 2016-01-01) -- the largest available "most recent,
    not otherwise used" slice per SPEC.md's wording, distinct from both
    the walk-forward-trained region and the final baseline test set. The
    absence of a sharp shift here is itself a real, stated finding
    (contrast with finance/macro in the paper's Discussion), not a
    fabricated one.
    """
    if dataset == "finance":
        return pd.Timestamp("2020-01-01"), pd.Timestamp("2022-01-01")
    if dataset == "macro":
        return pd.Timestamp("2021-01-01"), pd.Timestamp("2024-01-01")
    if dataset == "energy":
        return pd.Timestamp("2014-01-01"), pd.Timestamp("2016-01-01")
    raise ValueError(f"unknown dataset: {dataset}")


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
