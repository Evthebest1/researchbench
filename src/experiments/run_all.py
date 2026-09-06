"""Run the full robustness experiment suite (SPEC.md §7) across every
dataset with pulled data and every model (SPEC.md §3), writing one JSON
record per run to `results/raw/*.json`, exactly matching the SPEC.md §6
schema. Also runs the §5 seed-robustness check on request.

Usage:
    python -m src.experiments.run_all
    python -m src.experiments.run_all --datasets finance,macro
    python -m src.experiments.run_all --seed-check
    python -m src.experiments.run_all --models naive,ols --datasets finance
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from src.config import ROOT, load_config
from src.data.splits import distribution_shift_split, final_test_split
from src.evaluation.calibration import coverage
from src.evaluation.interpretability import compute_shap_summary
from src.evaluation.metrics import build_result_record
from src.evaluation.robustness import (
    inject_feature_noise,
    inject_missing,
    inject_outliers,
    small_data_window,
)
from src.evaluation.significance import pairwise_significance
from src.models.baseline import NaiveBaseline
from src.models.linear import OLSModel
from src.models.neural_network import NeuralNetworkModel
from src.models.random_forest import RandomForestModel
from src.models.ridge_lasso import LassoModel, RidgeModel
from src.models.xgboost_model import XGBoostModel

DATASETS = ["finance", "macro", "energy"]
SEED_CHECK_SEEDS = [42, 123, 2024]
OUTPUT_DIR = ROOT / "results" / "raw"

# Model factories: (walk_forward_step, seed) -> fresh, unfitted model. naive
# and ols ignore both args (no tuning, no randomness) but take the same
# signature so the runner loop doesn't special-case them.
MODEL_FACTORIES = {
    "naive": lambda step, seed: NaiveBaseline(),
    "ols": lambda step, seed: OLSModel(),
    "ridge": lambda step, seed: RidgeModel(walk_forward_step=step, seed=seed),
    "lasso": lambda step, seed: LassoModel(walk_forward_step=step, seed=seed),
    "random_forest": lambda step, seed: RandomForestModel(walk_forward_step=step, seed=seed),
    "xgboost": lambda step, seed: XGBoostModel(walk_forward_step=step, seed=seed),
    "neural_net": lambda step, seed: NeuralNetworkModel(walk_forward_step=step, seed=seed),
}


def _period_str(index: pd.DatetimeIndex) -> str:
    return f"{index.min().date()}/{index.max().date()}"


def _select(df: pd.DataFrame, name: str, target_col: str, feature_cols: list[str]) -> pd.DataFrame:
    return df if name == "naive" else df[feature_cols]


def _write_record(record: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{record['dataset']}_{record['model']}_{record['experiment']}_seed{record['seed']}.json"
    path.write_text(json.dumps(record, indent=2))


def run_dataset(dataset: str, model_names: list[str], seed: int = 42) -> None:
    cfg = load_config(dataset)
    processed_path = ROOT / cfg["processed_path"]
    if not processed_path.exists():
        print(f"{dataset}: no processed data at {processed_path}, skipping (run src.data.pipeline first)")
        return

    df = pd.read_csv(processed_path, index_col=0, parse_dates=True)
    target_col = cfg["target"]["name"]
    feature_cols = cfg["features"]
    step = pd.DateOffset(years=cfg["walk_forward_step_years"])
    small_data_years = cfg["small_data_years"]

    test_start, _ = final_test_split(df.index)
    train_val = df[df.index < test_start]
    test = df[df.index >= test_start]

    y_train = train_val[target_col]
    y_test = test[target_col]
    train_period = _period_str(train_val.index)
    test_period = _period_str(test.index)

    fitted = {}
    errors = {}
    for name in model_names:
        X_train = _select(train_val, name, target_col, feature_cols)
        X_test = _select(test, name, target_col, feature_cols)

        model = MODEL_FACTORIES[name](step, seed)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        fitted[name] = (model, X_train, X_test)
        errors[name] = (y_test.to_numpy() - preds)

    sig = pairwise_significance(errors) if len(model_names) > 1 else {n: {} for n in model_names}

    for name in model_names:
        model, X_train, X_test = fitted[name]
        preds = model.predict(X_test)
        lower80, upper80 = model.predict_interval(X_test, 0.80)
        lower95, upper95 = model.predict_interval(X_test, 0.95)
        record = build_result_record(
            dataset=dataset, model=name, experiment="baseline", seed=seed,
            train_period=train_period, test_period=test_period,
            y_true=y_test, y_pred=preds,
            coverage_80=coverage(y_test, lower80, upper80),
            coverage_95=coverage(y_test, lower95, upper95),
            dm_test_vs=sig[name],
        )
        _write_record(record)
    print(f"{dataset}: baseline written for {model_names}")

    if "xgboost" in model_names:
        xgb_model, _, X_test = fitted["xgboost"]
        _, fig_path = compute_shap_summary(xgb_model, X_test, dataset)
        print(f"{dataset}: SHAP summary -> {fig_path}")

    for name in model_names:
        model, X_train, X_test = fitted[name]

        X_train_small, y_train_small = small_data_window(X_train, y_train, small_data_years)
        _run_variant(dataset, name, step, seed, "small_data", X_train_small, y_train_small, X_test, y_test,
                     train_period=_period_str(X_train_small.index), test_period=test_period)

        y_train_outliers = inject_outliers(y_train)
        _run_variant(dataset, name, step, seed, "outliers", X_train, y_train_outliers, X_test, y_test,
                     train_period=train_period, test_period=test_period)

        _run_predict_only(dataset, name, seed, "feature_noise", model, inject_feature_noise(X_test), y_test,
                           train_period, test_period)
        _run_predict_only(dataset, name, seed, "missing_data_10", model, inject_missing(X_test, 0.10), y_test,
                           train_period, test_period)
        _run_predict_only(dataset, name, seed, "missing_data_25", model, inject_missing(X_test, 0.25), y_test,
                           train_period, test_period)

    try:
        shift_start, shift_end = distribution_shift_split(dataset, df.index)
    except NotImplementedError as e:
        print(f"{dataset}: distribution_shift skipped -- {e}")
    else:
        shift_train = df[df.index < shift_start]
        shift_test = df[(df.index >= shift_start) & (df.index < shift_end)]
        for name in model_names:
            X_tr = _select(shift_train, name, target_col, feature_cols)
            X_te = _select(shift_test, name, target_col, feature_cols)
            _run_variant(dataset, name, step, seed, "distribution_shift", X_tr, shift_train[target_col],
                         X_te, shift_test[target_col],
                         train_period=_period_str(shift_train.index), test_period=_period_str(shift_test.index))

    print(f"{dataset}: robustness suite complete for {model_names}")


def _run_variant(dataset, name, step, seed, experiment, X_train, y_train, X_test, y_test, train_period, test_period):
    model = MODEL_FACTORIES[name](step, seed)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    lower80, upper80 = model.predict_interval(X_test, 0.80)
    lower95, upper95 = model.predict_interval(X_test, 0.95)
    record = build_result_record(
        dataset=dataset, model=name, experiment=experiment, seed=seed,
        train_period=train_period, test_period=test_period,
        y_true=y_test, y_pred=preds,
        coverage_80=coverage(y_test, lower80, upper80),
        coverage_95=coverage(y_test, lower95, upper95),
    )
    _write_record(record)


def _run_predict_only(dataset, name, seed, experiment, model, X_test, y_test, train_period, test_period):
    preds = model.predict(X_test)
    lower80, upper80 = model.predict_interval(X_test, 0.80)
    lower95, upper95 = model.predict_interval(X_test, 0.95)
    record = build_result_record(
        dataset=dataset, model=name, experiment=experiment, seed=seed,
        train_period=train_period, test_period=test_period,
        y_true=y_test, y_pred=preds,
        coverage_80=coverage(y_test, lower80, upper80),
        coverage_95=coverage(y_test, lower95, upper95),
    )
    _write_record(record)


def run_seed_check(dataset: str, model_names: list[str]) -> None:
    """SPEC.md §5: re-run the baseline experiment only, for all six models,
    with seeds {42, 123, 2024} -- written under experiment="seed_check" so
    it never overwrites the primary experiment="baseline" records."""
    cfg = load_config(dataset)
    processed_path = ROOT / cfg["processed_path"]
    if not processed_path.exists():
        print(f"{dataset}: no processed data, skipping seed check")
        return

    df = pd.read_csv(processed_path, index_col=0, parse_dates=True)
    target_col = cfg["target"]["name"]
    feature_cols = cfg["features"]
    step = pd.DateOffset(years=cfg["walk_forward_step_years"])

    test_start, _ = final_test_split(df.index)
    train_val = df[df.index < test_start]
    test = df[df.index >= test_start]
    y_train, y_test = train_val[target_col], test[target_col]
    train_period, test_period = _period_str(train_val.index), _period_str(test.index)

    for seed in SEED_CHECK_SEEDS:
        for name in model_names:
            X_train = _select(train_val, name, target_col, feature_cols)
            X_test = _select(test, name, target_col, feature_cols)
            _run_variant(dataset, name, step, seed, "seed_check", X_train, y_train, X_test, y_test,
                         train_period, test_period)
    print(f"{dataset}: seed check complete for {model_names}, seeds {SEED_CHECK_SEEDS}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--models", default=",".join(MODEL_FACTORIES))
    parser.add_argument("--seed-check", action="store_true")
    args = parser.parse_args()

    datasets = args.datasets.split(",")
    models = args.models.split(",")

    for ds in datasets:
        run_dataset(ds, models)
        if args.seed_check:
            run_seed_check(ds, models)
