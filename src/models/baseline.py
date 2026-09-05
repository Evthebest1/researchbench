"""Naive baseline (SPEC.md §3.1): persistence for finance/energy
("tomorrow=today"), seasonal naive for macro ("same month last year").
Never skipped -- the floor every other model must beat.

Reads the dataset's precomputed `_naive_ref` column (see
src/data/features.py) rather than reconstructing the lag itself, so the
interface matches every other model exactly: fit(X_train, y_train),
predict(X_test), predict_interval(X_test, level).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base import residual_normal_interval


class NaiveBaseline:
    def __init__(self, ref_col: str = "_naive_ref"):
        self.ref_col = ref_col
        self.residual_std_ = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "NaiveBaseline":
        pred = X_train[self.ref_col]
        self.residual_std_ = float((y_train - pred).std())
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        return X_test[self.ref_col].to_numpy()

    def predict_interval(self, X_test: pd.DataFrame, level: float):
        return residual_normal_interval(self.predict(X_test), self.residual_std_, level)
