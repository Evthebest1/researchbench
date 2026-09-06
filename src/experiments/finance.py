"""Fit and sanity-check the Phase 2/3/4 models on real, already-downloaded
finance data (SPEC.md Phase 2: naive, OLS, Ridge, Lasso; Phase 3: Random
Forest, XGBoost; Phase 4: neural network). Run with:
python -m src.experiments.finance
"""
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import ROOT, load_config
from src.data.splits import final_test_split, walk_forward_folds
from src.models.baseline import NaiveBaseline
from src.models.linear import OLSModel
from src.models.neural_network import NeuralNetworkModel
from src.models.random_forest import RandomForestModel
from src.models.ridge_lasso import LassoModel, RidgeModel
from src.models.xgboost_model import XGBoostModel


def load_processed(dataset: str) -> tuple[pd.DataFrame, dict]:
    cfg = load_config(dataset)
    df = pd.read_csv(ROOT / cfg["processed_path"], index_col=0, parse_dates=True)
    return df, cfg


def coverage(y_true: pd.Series, lower, upper) -> float:
    y = y_true.to_numpy()
    return float(((y >= lower) & (y <= upper)).mean())


def run(dataset: str = "finance") -> None:
    df, cfg = load_processed(dataset)
    target_col = cfg["target"]["name"]
    feature_cols = cfg["features"]
    step = pd.DateOffset(years=cfg["walk_forward_step_years"])

    test_start, test_frac = final_test_split(df.index)
    print(f"final test split: {test_start.date()} (holds out {test_frac:.1%} of rows)")

    train_val = df[df.index < test_start]
    test = df[df.index >= test_start]

    folds = walk_forward_folds(train_val.index, step=step)
    print(f"{len(folds)} walk-forward folds on the training/validation portion")

    X_train_full = train_val.drop(columns=[target_col])
    y_train = train_val[target_col]
    X_test_full = test.drop(columns=[target_col])
    y_test = test[target_col]

    models = {
        "naive": NaiveBaseline(),
        "ols": OLSModel(),
        "ridge": RidgeModel(walk_forward_step=step),
        "lasso": LassoModel(walk_forward_step=step),
        "random_forest": RandomForestModel(walk_forward_step=step),
        "xgboost": XGBoostModel(walk_forward_step=step),
        "neural_net": NeuralNetworkModel(walk_forward_step=step),
    }

    for name, model in models.items():
        X_train = X_train_full if name == "naive" else X_train_full[feature_cols]
        X_test = X_test_full if name == "naive" else X_test_full[feature_cols]

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        rmse = mean_squared_error(y_test, preds) ** 0.5
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)

        lower80, upper80 = model.predict_interval(X_test, 0.80)
        cov80 = coverage(y_test, lower80, upper80)

        extra = ""
        if getattr(model, "best_params_", None):
            extra = f", best_params={model.best_params_}"

        print(
            f"{name:>6}: RMSE={rmse:.5f} MAE={mae:.5f} R2={r2:.3f} "
            f"coverage_80={cov80:.2f}{extra}"
        )


if __name__ == "__main__":
    run()
