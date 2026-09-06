"""Sanity tests for the Phase 5 evaluation framework (SPEC.md §6): metrics,
calibration, significance testing, and SHAP interpretability.
"""
import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from src.evaluation.calibration import coverage, reliability_diagram_data
from src.evaluation.interpretability import compute_shap_summary
from src.evaluation.metrics import build_result_record, git_commit, point_metrics
from src.evaluation.significance import (
    bootstrap_rmse_diff_ci,
    diebold_mariano,
    pairwise_significance,
)


def test_point_metrics_matches_known_values_and_gates_mape_by_dataset():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.0, 2.0, 3.0, 5.0])  # single error of +1 on the last point

    finance = point_metrics(y_true, y_pred, "finance")
    assert finance["mape"] is None
    assert finance["rmse"] == pytest.approx(0.5)
    assert finance["mae"] == pytest.approx(0.25)

    macro = point_metrics(y_true, y_pred, "macro")
    energy = point_metrics(y_true, y_pred, "energy")
    assert macro["mape"] is not None
    assert energy["mape"] is not None


def test_build_result_record_matches_spec_schema():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.1, 1.9, 3.2])

    record = build_result_record(
        dataset="finance",
        model="ols",
        experiment="baseline",
        seed=42,
        train_period="2005-01-01/2018-12-31",
        test_period="2019-01-01/2020-12-31",
        y_true=y_true,
        y_pred=y_pred,
        coverage_80=0.8,
        coverage_95=0.95,
    )

    expected_keys = {
        "dataset", "model", "experiment", "seed", "git_commit", "train_period",
        "test_period", "rmse", "mae", "mape", "r2", "coverage_80", "coverage_95",
        "dm_test_vs", "run_timestamp",
    }
    assert set(record.keys()) == expected_keys
    assert record["git_commit"] == git_commit()
    assert len(record["git_commit"]) == 40
    assert record["run_timestamp"].endswith("Z")


def test_coverage_counts_points_inside_the_interval():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    lower = np.array([0.5, 1.5, 2.5, 3.5])
    upper = np.array([1.5, 2.5, 3.5, 3.9])  # last point (4.0) falls outside

    assert coverage(y_true, lower, upper) == pytest.approx(0.75)


class _FixedIntervalModel:
    """predict_interval widens with level -- what a reliability diagram
    actually needs to distinguish nominal levels."""

    def predict_interval(self, X, level: float):
        n = len(X)
        margin = level  # wider interval for higher nominal level
        return np.full(n, 2.0 - margin), np.full(n, 2.0 + margin)


def test_reliability_diagram_data_covers_every_requested_level():
    X = pd.DataFrame({"x": range(10)})
    y_true = pd.Series([2.0] * 10)  # always inside every interval by construction

    points = reliability_diagram_data(_FixedIntervalModel(), X, y_true, levels=[0.5, 0.8, 0.95])

    assert [p["nominal"] for p in points] == [0.5, 0.8, 0.95]
    assert all(p["empirical"] == pytest.approx(1.0) for p in points)


def test_diebold_mariano_favors_the_clearly_more_accurate_model():
    rng = np.random.default_rng(0)
    errors_a = rng.normal(scale=0.1, size=200)  # much more accurate
    errors_b = rng.normal(scale=2.0, size=200)

    stat, p_value = diebold_mariano(errors_a, errors_b)
    assert stat < 0  # a's squared errors are smaller than b's
    assert p_value < 0.05


def test_diebold_mariano_handles_identical_errors_without_dividing_by_zero():
    errors = np.ones(50) * 0.5
    stat, p_value = diebold_mariano(errors, errors)
    assert stat == 0.0
    assert p_value == 1.0


def test_bootstrap_rmse_diff_ci_is_ordered_and_reflects_which_model_is_worse():
    rng = np.random.default_rng(1)
    errors_a = rng.normal(scale=0.1, size=100)
    errors_b = rng.normal(scale=2.0, size=100)

    lo, hi = bootstrap_rmse_diff_ci(errors_a, errors_b, n_boot=500)
    assert lo <= hi
    assert hi < 0  # a's RMSE is reliably lower than b's


def test_pairwise_significance_picks_method_by_sample_size():
    rng = np.random.default_rng(2)
    errors = {
        "good": rng.normal(scale=0.1, size=100),
        "bad": rng.normal(scale=2.0, size=100),
    }

    large_n = pairwise_significance(errors)
    assert large_n["good"]["bad"]["method"] == "dm"
    assert large_n["good"]["bad"]["stat"] == pytest.approx(-large_n["bad"]["good"]["stat"])

    small_errors = {k: v[:20] for k, v in errors.items()}
    small_n = pairwise_significance(small_errors)
    assert small_n["good"]["bad"]["method"] == "bootstrap"


def test_compute_shap_summary_ranks_the_informative_feature_first(tmp_path):
    rng = np.random.default_rng(3)
    n = 200
    X = pd.DataFrame(
        {"informative": rng.normal(size=n), "noise": rng.normal(size=n) * 1e-6}
    )
    y = X["informative"] * 5.0

    class _Wrapper:
        pass

    wrapper = _Wrapper()
    wrapper.model = XGBRegressor(n_estimators=50, max_depth=3, random_state=42).fit(X, y)

    top_features, path = compute_shap_summary(wrapper, X, "finance", output_dir=tmp_path, top_n=2)

    assert path.exists()
    assert top_features[0][0] == "informative"
    assert len(top_features) == 2
