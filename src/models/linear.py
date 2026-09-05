"""Ordinary least squares baseline (SPEC.md §3)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.models.base import residual_normal_interval


class OLSModel:
    def __init__(self):
        self.model = LinearRegression()
        self.residual_std_ = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "OLSModel":
        self.model.fit(X_train, y_train)
        residuals = y_train - self.model.predict(X_train)
        self.residual_std_ = float(residuals.std())
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X_test)

    def predict_interval(self, X_test: pd.DataFrame, level: float):
        return residual_normal_interval(self.predict(X_test), self.residual_std_, level)
