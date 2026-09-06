"""XGBoost, tuned by randomized search over walk-forward folds (SPEC.md
§3, §5): budget 25 iterations, seed 42, scored only on the walk-forward
validation folds -- never the final test set.

Prediction intervals use XGBoost's native quantile-loss objective
(`reg:quantileerror`, SPEC.md §3), refit at the point model's tuned
hyperparameters rather than re-searching -- the search budget is 25
iterations for the model, not 75 for three quantile variants of it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBRegressor

from src.data.splits import walk_forward_folds

SEARCH_BUDGET = 25
SEED = 42

PARAM_GRID = {
    "n_estimators": [100, 300, 500],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.7, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.9, 1.0],
}


class XGBoostModel:
    def __init__(self, walk_forward_step: pd.DateOffset, seed: int = SEED):
        self.walk_forward_step = walk_forward_step
        self.seed = seed
        self.model: XGBRegressor | None = None
        self.best_params_ = None
        self._quantile_models: dict[float, XGBRegressor] = {}

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "XGBoostModel":
        folds = walk_forward_folds(X_train.index, step=self.walk_forward_step)
        search = RandomizedSearchCV(
            estimator=XGBRegressor(random_state=self.seed, n_jobs=-1),
            param_distributions=PARAM_GRID,
            n_iter=SEARCH_BUDGET,
            cv=folds,
            scoring="neg_root_mean_squared_error",
            random_state=self.seed,
        )
        search.fit(X_train, y_train)
        self.model = search.best_estimator_
        self.best_params_ = search.best_params_
        self._X_train, self._y_train = X_train, y_train
        self._quantile_models = {}
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X_test)

    def _quantile_model(self, alpha: float) -> XGBRegressor:
        if alpha not in self._quantile_models:
            model = XGBRegressor(
                objective="reg:quantileerror",
                quantile_alpha=alpha,
                random_state=self.seed,
                n_jobs=-1,
                **self.best_params_,
            )
            model.fit(self._X_train, self._y_train)
            self._quantile_models[alpha] = model
        return self._quantile_models[alpha]

    def predict_interval(self, X_test: pd.DataFrame, level: float):
        alpha = (1 - level) / 2
        lower = self._quantile_model(alpha).predict(X_test)
        upper = self._quantile_model(1 - alpha).predict(X_test)
        return lower, upper
