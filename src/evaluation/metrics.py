"""Point-accuracy metrics and the standardized result record (SPEC.md §6).

RMSE/MAE/R2 for every model x dataset x fold. MAPE only for macro and energy
-- finance's target is a volatility that can sit near zero, where MAPE
blows up (SPEC.md §2's guard), so it is reported as `None` there rather
than as a misleadingly huge number.
"""
from __future__ import annotations

import subprocess
from datetime import datetime, timezone

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)

from src.config import ROOT

# MAPE is unstable near zero, which finance's volatility target can
# approach (SPEC.md §2.1, §6) -- omit it there rather than report a
# misleading number.
MAPE_DATASETS = {"macro", "energy"}


def point_metrics(y_true: np.ndarray, y_pred: np.ndarray, dataset: str) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred))
        if dataset in MAPE_DATASETS
        else None,
    }


def git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def build_result_record(
    *,
    dataset: str,
    model: str,
    experiment: str,
    seed: int,
    train_period: str,
    test_period: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    coverage_80: float,
    coverage_95: float,
    dm_test_vs: dict | None = None,
) -> dict:
    """Assemble one record matching the SPEC.md §6 schema exactly. Callers
    (the experiment runners) are responsible for writing it to
    `results/raw/*.json` -- one JSON object per run.
    """
    metrics = point_metrics(y_true, y_pred, dataset)
    return {
        "dataset": dataset,
        "model": model,
        "experiment": experiment,
        "seed": seed,
        "git_commit": git_commit(),
        "train_period": train_period,
        "test_period": test_period,
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "mape": metrics["mape"],
        "r2": metrics["r2"],
        "coverage_80": coverage_80,
        "coverage_95": coverage_95,
        "dm_test_vs": dm_test_vs or {},
        "run_timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
