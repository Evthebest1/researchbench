"""Tests for the time-aware splitting logic in src/data/splits.py --
SPEC.md §4 explicitly forbids random k-fold here, so the walk-forward and
final-test-boundary logic is exactly the kind of branching worth a
runnable check.
"""
import pandas as pd
import pytest

from src.data.splits import distribution_shift_split, final_test_split, walk_forward_folds


def test_final_test_split_lands_in_target_band_for_long_series():
    index = pd.date_range("2000-01-01", periods=20 * 365, freq="D")

    boundary, frac = final_test_split(index)

    assert 0.15 <= frac <= 0.20
    assert boundary.month == 1 and boundary.day == 1


def test_final_test_split_never_touches_data_before_boundary():
    index = pd.date_range("2005-01-01", periods=15 * 365, freq="D")
    boundary, _ = final_test_split(index)

    train_val = index[index < boundary]
    test = index[index >= boundary]

    assert len(train_val) + len(test) == len(index)
    assert train_val.max() < boundary <= test.min()


def test_final_test_split_degrades_gracefully_for_short_series():
    # Only 4 calendar years -- no Jan-1 boundary may land inside [0.15, 0.20]
    # exactly, but the function must still return its closest candidate
    # rather than raising.
    index = pd.date_range("2020-01-01", periods=4 * 365, freq="D")
    boundary, frac = final_test_split(index)
    assert 0 < frac < 1


def test_walk_forward_folds_are_expanding_and_never_look_ahead():
    index = pd.date_range("2000-01-01", periods=10 * 365, freq="D")
    folds = walk_forward_folds(index, step=pd.DateOffset(years=1))

    assert len(folds) >= 4
    prev_train_size = 0
    for train_idx, val_idx in folds:
        assert train_idx.max() < val_idx.min()  # no look-ahead
        assert len(train_idx) > prev_train_size  # expanding window
        prev_train_size = len(train_idx)


def test_walk_forward_folds_first_window_is_roughly_half():
    index = pd.date_range("2000-01-01", periods=10 * 365, freq="D")
    folds = walk_forward_folds(index, step=pd.DateOffset(years=1))

    first_train_frac = len(folds[0][0]) / len(index)
    assert 0.45 <= first_train_frac <= 0.55


def test_walk_forward_folds_empty_for_single_point_series():
    index = pd.date_range("2020-01-01", periods=1, freq="D")
    assert walk_forward_folds(index, step=pd.DateOffset(years=1)) == []


@pytest.mark.parametrize(
    "dataset,expected",
    [
        ("finance", (pd.Timestamp("2020-01-01"), pd.Timestamp("2022-01-01"))),
        ("macro", (pd.Timestamp("2021-01-01"), pd.Timestamp("2024-01-01"))),
        ("energy", (pd.Timestamp("2014-01-01"), pd.Timestamp("2016-01-01"))),
    ],
)
def test_distribution_shift_split_matches_spec_mandated_windows(dataset, expected):
    assert distribution_shift_split(dataset, pd.date_range("2000-01-01", "2025-01-01")) == expected


def test_distribution_shift_split_rejects_unknown_dataset():
    with pytest.raises(ValueError):
        distribution_shift_split("nonsense", pd.date_range("2000-01-01", "2025-01-01"))
