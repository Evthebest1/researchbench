"""Robustness experiment transforms (SPEC.md §7). Each function produces a
corrupted/reduced copy of train or test data; the experiment runner fits
and/or predicts on that copy and compares against the model's own baseline
RMSE via `relative_degradation`.

Two design choices not pinned down by SPEC.md's wording, made explicit here
so they're documented rather than silently assumed:
- Feature noise and missing-data corruption are applied at test time (SPEC.md
  says "at test time" for noise; extended the same way to missing-data since
  both simulate degraded input at deployment, not degraded training data).
- Outlier injection corrupts training *targets* (the classic outlier-
  robustness setup for regression -- mislabeled/extreme observations in the
  data the model learns from), calibrated to the target's own scale.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def small_data_window(X_train: pd.DataFrame, y_train: pd.Series, years: int) -> tuple[pd.DataFrame, pd.Series]:
    """Restrict training data to its most recent `years` (SPEC.md §7 #2)."""
    cutoff = X_train.index.max() - pd.DateOffset(years=years)
    mask = X_train.index > cutoff
    return X_train.loc[mask], y_train.loc[mask]


def inject_feature_noise(
    X: pd.DataFrame, feature_frac: float = 0.5, scale: float = 1.0, seed: int = 42
) -> pd.DataFrame:
    """Gaussian noise calibrated to each corrupted feature's own std
    (SPEC.md §7 #3), added to a random `feature_frac` of the columns."""
    rng = np.random.default_rng(seed)
    X = X.copy()
    n_cols = max(1, round(len(X.columns) * feature_frac))
    cols = rng.choice(X.columns, size=n_cols, replace=False)
    for col in cols:
        noise = rng.normal(scale=scale * X[col].std(), size=len(X))
        X[col] = X[col] + noise
    return X


def inject_missing(X: pd.DataFrame, missing_frac: float, seed: int = 42) -> pd.DataFrame:
    """Randomly null out `missing_frac` of feature cells, then median-impute
    (SPEC.md §7 #4)."""
    rng = np.random.default_rng(seed)
    mask = pd.DataFrame(rng.random(X.shape) < missing_frac, index=X.index, columns=X.columns)
    X = X.mask(mask)
    return X.fillna(X.median())


def inject_outliers(
    y_train: pd.Series, frac: float = 0.02, magnitude_std: float = 10.0, seed: int = 42
) -> pd.Series:
    """Replace a small fraction of training targets with synthetic extreme
    values, calibrated to the target's own mean/std (SPEC.md §7 #5)."""
    rng = np.random.default_rng(seed)
    y_train = y_train.copy()
    n = max(1, round(len(y_train) * frac))
    idx = rng.choice(y_train.index, size=n, replace=False)
    signs = rng.choice([-1.0, 1.0], size=n)
    y_train.loc[idx] = y_train.mean() + signs * magnitude_std * y_train.std()
    return y_train


def relative_degradation(baseline_rmse: float, experiment_rmse: float) -> float:
    """% increase in RMSE vs. the model's own baseline (SPEC.md §7) -- makes
    degradation comparable across datasets with very different natural
    scales."""
    return (experiment_rmse - baseline_rmse) / baseline_rmse * 100
