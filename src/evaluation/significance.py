"""Significance testing (SPEC.md §6): Diebold-Mariano on paired forecast
errors, per dataset, with a bootstrapped-CI fallback for datasets (macro)
too short for DM's asymptotic normal approximation to be trustworthy.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

# Below this many test-period observations, DM's asymptotic p-value is not
# trustworthy (SPEC.md §6) -- macro's monthly frequency puts it here.
MIN_OBS_FOR_DM = 30


def _autocovariance(d: np.ndarray, lag: int) -> float:
    n = len(d)
    d_mean = d.mean()
    return float(np.sum((d[: n - lag] - d_mean) * (d[lag:] - d_mean)) / n)


def diebold_mariano(errors_a: np.ndarray, errors_b: np.ndarray, h: int = 1) -> tuple[float, float]:
    """DM test on squared-error loss differentials, HAC variance with
    `h - 1` lags (h = forecast horizon in steps; every target in this
    project is 1-step-ahead, so h=1 -- no autocorrelation correction needed,
    but the general form is kept since it costs nothing extra).
    """
    errors_a, errors_b = np.asarray(errors_a), np.asarray(errors_b)
    d = errors_a**2 - errors_b**2
    n = len(d)

    var_d = _autocovariance(d, 0) + 2 * sum(_autocovariance(d, lag) for lag in range(1, h))
    var_mean_d = var_d / n
    if var_mean_d <= 0:
        return 0.0, 1.0

    dm_stat = float(d.mean() / np.sqrt(var_mean_d))
    p_value = float(2 * (1 - stats.norm.cdf(abs(dm_stat))))
    return dm_stat, p_value


def bootstrap_rmse_diff_ci(
    errors_a: np.ndarray, errors_b: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42
) -> tuple[float, float]:
    """Bootstrapped CI on RMSE(a) - RMSE(b), for datasets too short for a
    reliable DM p-value (SPEC.md §6). Resamples paired (a, b) errors with
    replacement so the pairing per test observation is preserved.
    """
    errors_a, errors_b = np.asarray(errors_a), np.asarray(errors_b)
    n = len(errors_a)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rmse_a = np.sqrt(np.mean(errors_a[idx] ** 2))
        rmse_b = np.sqrt(np.mean(errors_b[idx] ** 2))
        diffs[i] = rmse_a - rmse_b
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def pairwise_significance(errors: dict[str, np.ndarray], h: int = 1) -> dict[str, dict[str, dict]]:
    """All pairwise comparisons among `errors` (model name -> forecast
    errors on the same test period). Uses DM when there are enough
    observations, otherwise the bootstrap fallback (SPEC.md §6) -- picked
    automatically from sample size so callers don't have to know which
    dataset needs which method.
    """
    n = len(next(iter(errors.values())))
    use_dm = n >= MIN_OBS_FOR_DM

    result: dict[str, dict[str, dict]] = {name: {} for name in errors}
    names = list(errors)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if use_dm:
                stat, p_value = diebold_mariano(errors[a], errors[b], h=h)
                entry_ab = {"method": "dm", "stat": stat, "p_value": p_value}
                entry_ba = {"method": "dm", "stat": -stat, "p_value": p_value}
            else:
                lo, hi = bootstrap_rmse_diff_ci(errors[a], errors[b])
                entry_ab = {"method": "bootstrap", "rmse_diff_ci": [lo, hi]}
                entry_ba = {"method": "bootstrap", "rmse_diff_ci": [-hi, -lo]}
            result[a][b] = entry_ab
            result[b][a] = entry_ba
    return result
