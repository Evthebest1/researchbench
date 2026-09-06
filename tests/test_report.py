"""Tests for src/evaluation/report.py -- the table-building logic branches
on experiment type and dedupes pairwise significance rows, exactly the
kind of thing worth a runnable check before it feeds the paper's numbers.
"""
import pandas as pd

from src.evaluation.report import accuracy_table, robustness_table, seed_check_table, significance_table


def _records():
    return pd.DataFrame(
        [
            {
                "dataset": "finance", "model": "xgboost", "experiment": "baseline",
                "rmse": 1.0, "mae": 0.5, "mape": None, "r2": 0.4,
                "dm_test_vs": {"naive": {"method": "dm", "stat": 2.0, "p_value": 0.01}},
            },
            {
                "dataset": "finance", "model": "naive", "experiment": "baseline",
                "rmse": 2.0, "mae": 1.0, "mape": None, "r2": 0.1,
                "dm_test_vs": {"xgboost": {"method": "dm", "stat": -2.0, "p_value": 0.01}},
            },
            {
                "dataset": "finance", "model": "xgboost", "experiment": "outliers",
                "rmse": 1.5, "mae": 0.7, "mape": None, "r2": 0.3, "dm_test_vs": {},
            },
        ]
    )


def test_accuracy_table_keeps_only_baseline():
    acc = accuracy_table(_records())
    assert len(acc) == 2
    assert set(acc["model"]) == {"xgboost", "naive"}


def test_robustness_table_computes_relative_degradation():
    rob = robustness_table(_records())
    assert len(rob) == 1
    row = rob.iloc[0]
    assert row["experiment"] == "outliers"
    assert row["baseline_rmse"] == 1.0
    assert abs(row["relative_degradation_pct"] - 50.0) < 1e-9


def test_significance_table_dedupes_pairs():
    sig = significance_table(_records())
    assert len(sig) == 1
    assert sig.iloc[0]["significant_p05"]


def test_seed_check_table_empty_when_no_seed_check_rows():
    assert seed_check_table(_records()).empty


if __name__ == "__main__":
    test_accuracy_table_keeps_only_baseline()
    test_robustness_table_computes_relative_degradation()
    test_significance_table_dedupes_pairs()
    test_seed_check_table_empty_when_no_seed_check_rows()
    print("ok")
