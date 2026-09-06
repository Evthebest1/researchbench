"""Random Forest, tuned by randomized search over walk-forward folds
(SPEC.md §3, §5): budget 25 iterations, seed 42, scored only on the
walk-forward validation folds -- never the final test set.

Prediction intervals use quantile regression forests (Meinshausen 2006):
each tree's leaves partition the training data, and a test point's interval
is the empirical quantile of the *training targets* that fall into the same
leaves across all trees -- not the quantile of the trees' own point
predictions, which was tried first and badly under-covered (~0.34 actual
vs. 0.80 nominal on real finance data) because leaf means are far less
dispersed than the outcomes within a leaf.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV

from src.data.splits import walk_forward_folds

SEARCH_BUDGET = 25
SEED = 42

PARAM_GRID = {
    "n_estimators": [100, 300, 500],
    "max_depth": [3, 5, 10, None],
    "min_samples_leaf": [1, 5, 10],
    "max_features": ["sqrt", "log2", 0.5],
}


class RandomForestModel:
    def __init__(self, walk_forward_step: pd.DateOffset, seed: int = SEED):
        self.walk_forward_step = walk_forward_step
        self.seed = seed
        self.model: RandomForestRegressor | None = None
        self.best_params_ = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "RandomForestModel":
        folds = walk_forward_folds(X_train.index, step=self.walk_forward_step)
        search = RandomizedSearchCV(
            estimator=RandomForestRegressor(random_state=self.seed, n_jobs=-1),
            param_distributions=PARAM_GRID,
            n_iter=SEARCH_BUDGET,
            cv=folds,
            scoring="neg_root_mean_squared_error",
            random_state=self.seed,
        )
        search.fit(X_train, y_train)
        self.model = search.best_estimator_
        self.best_params_ = search.best_params_

        y_arr = y_train.to_numpy()
        X_arr = X_train.to_numpy()
        self._leaf_to_y = []
        for tree in self.model.estimators_:
            leaf_ids = tree.apply(X_arr)
            leaf_to_y = defaultdict(list)
            for leaf, target in zip(leaf_ids, y_arr):
                leaf_to_y[leaf].append(target)
            self._leaf_to_y.append(leaf_to_y)
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X_test)

    def predict_interval(self, X_test: pd.DataFrame, level: float):
        X_arr = X_test.to_numpy()
        n_test = len(X_arr)
        samples: list[list[float]] = [[] for _ in range(n_test)]
        for tree, leaf_to_y in zip(self.model.estimators_, self._leaf_to_y):
            leaf_ids = tree.apply(X_arr)
            for row, leaf in enumerate(leaf_ids):
                samples[row].extend(leaf_to_y.get(leaf, []))

        alpha = (1 - level) / 2
        lower = np.array([np.quantile(s, alpha) for s in samples])
        upper = np.array([np.quantile(s, 1 - alpha) for s in samples])
        return lower, upper
