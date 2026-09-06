"""Sanity tests for the Phase 6 robustness transforms (SPEC.md §7)."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.robustness import (
    inject_feature_noise,
    inject_missing,
    inject_outliers,
    relative_degradation,
    small_data_window,
)


def _synthetic_frame(n=400, n_features=4, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=n, freq="D")
    X = pd.DataFrame(
        rng.normal(size=(n, n_features)), columns=[f"x{i}" for i in range(n_features)], index=dates
    )
    y = pd.Series(rng.normal(size=n), index=dates)
    return X, y


def test_small_data_window_keeps_only_the_recent_years():
    X, y = _synthetic_frame(n=400)
    X_small, y_small = small_data_window(X, y, years=1)

    assert X_small.index.min() > X.index.max() - pd.DateOffset(years=1)
    assert len(X_small) < len(X)
    assert len(X_small) == len(y_small)


def test_inject_feature_noise_only_touches_the_selected_fraction_of_columns():
    X, _ = _synthetic_frame(n_features=4)
    noisy = inject_feature_noise(X, feature_frac=0.5, scale=1.0, seed=1)

    changed_cols = [c for c in X.columns if not np.allclose(X[c], noisy[c])]
    unchanged_cols = [c for c in X.columns if np.allclose(X[c], noisy[c])]
    assert len(changed_cols) == 2
    assert len(unchanged_cols) == 2


def test_inject_missing_leaves_no_nans_and_matches_expected_mask():
    X, _ = _synthetic_frame(n=200, n_features=3)
    imputed = inject_missing(X, missing_frac=0.25, seed=2)

    assert not imputed.isna().any().any()

    rng = np.random.default_rng(2)
    expected_mask = rng.random(X.shape) < 0.25
    medians = X.to_numpy(dtype=float).copy()
    medians[expected_mask] = np.nan
    expected_medians = pd.DataFrame(medians, index=X.index, columns=X.columns).median()

    untouched = ~expected_mask
    assert np.allclose(imputed.to_numpy()[untouched], X.to_numpy()[untouched])
    for i, col in enumerate(X.columns):
        touched_rows = expected_mask[:, i]
        if touched_rows.any():
            assert np.allclose(imputed[col].to_numpy()[touched_rows], expected_medians[col])


def test_inject_outliers_replaces_only_a_small_fraction_with_extreme_values():
    _, y = _synthetic_frame(n=500)
    corrupted = inject_outliers(y, frac=0.02, magnitude_std=10.0, seed=3)

    changed = corrupted[~np.isclose(corrupted, y)]
    assert len(changed) == round(500 * 0.02)
    assert (np.abs(changed - y.mean()) > 5 * y.std()).all()


def test_relative_degradation_is_a_percentage_increase():
    assert relative_degradation(baseline_rmse=10.0, experiment_rmse=15.0) == pytest.approx(50.0)
    assert relative_degradation(baseline_rmse=10.0, experiment_rmse=10.0) == pytest.approx(0.0)
    assert relative_degradation(baseline_rmse=10.0, experiment_rmse=8.0) == pytest.approx(-20.0)
