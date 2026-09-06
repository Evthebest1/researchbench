"""Ridge and Lasso regression, tuned by randomized search over walk-forward
folds (SPEC.md §3, §5): budget 25 iterations, seed 42, scored only on the
walk-forward validation folds -- never the final test set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import RandomizedSearchCV

from src.data.splits import walk_forward_folds
from src.models.base import residual_normal_interval

SEARCH_BUDGET = 25
SEED = 42

RIDGE_ALPHA_GRID = list(np.logspace(-3, 3, 20))
LASSO_ALPHA_GRID = list(np.logspace(-3, 1, 20))


class _TunedLinearModel:
    estimator_cls = None
    alpha_grid: list[float] = []

    def __init__(self, walk_forward_step: pd.DateOffset, seed: int = SEED):
        self.walk_forward_step = walk_forward_step
        self.seed = seed
        self.model = None
        self.best_params_ = None
        self.residual_std_ = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "_TunedLinearModel":
        folds = walk_forward_folds(X_train.index, step=self.walk_forward_step)
        search = RandomizedSearchCV(
            estimator=self.estimator_cls(),
            param_distributions={"alpha": self.alpha_grid},
            n_iter=min(SEARCH_BUDGET, len(self.alpha_grid)),
            cv=folds,
            scoring="neg_root_mean_squared_error",
            random_state=self.seed,
        )
        search.fit(X_train, y_train)
        self.model = search.best_estimator_
        self.best_params_ = search.best_params_

        residuals = y_train - self.model.predict(X_train)
        self.residual_std_ = float(residuals.std())
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X_test)

    def predict_interval(self, X_test: pd.DataFrame, level: float):
        return residual_normal_interval(self.predict(X_test), self.residual_std_, level)


class RidgeModel(_TunedLinearModel):
    estimator_cls = Ridge
    alpha_grid = RIDGE_ALPHA_GRID


class LassoModel(_TunedLinearModel):
    estimator_cls = Lasso
    alpha_grid = LASSO_ALPHA_GRID
