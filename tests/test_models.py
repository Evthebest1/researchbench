"""Sanity tests for the Phase 2/3 models (SPEC.md §3, §5): the shared
prediction-interval math, and that each model's fit/predict/
predict_interval interface behaves as expected on small synthetic data.
"""
import numpy as np
import pandas as pd
import pytest

from src.models.base import residual_normal_interval
from src.models.baseline import NaiveBaseline
from src.models.linear import OLSModel
from src.models.neural_network import NeuralNetworkModel
from src.models.random_forest import RandomForestModel
from src.models.ridge_lasso import LassoModel, RidgeModel
from src.models.xgboost_model import XGBoostModel


def test_residual_normal_interval_widens_with_level():
    pred = np.array([10.0, 20.0])
    lower80, upper80 = residual_normal_interval(pred, residual_std=1.0, level=0.80)
    lower95, upper95 = residual_normal_interval(pred, residual_std=1.0, level=0.95)

    assert (upper95 - lower95 > upper80 - lower80).all()
    assert np.allclose((lower80 + upper80) / 2, pred)


def test_naive_baseline_uses_ref_column_directly():
    X_train = pd.DataFrame({"_naive_ref": [1.0, 2.0, 3.0]})
    y_train = pd.Series([1.1, 1.9, 3.2])
    X_test = pd.DataFrame({"_naive_ref": [4.0, 5.0]})

    model = NaiveBaseline().fit(X_train, y_train)
    preds = model.predict(X_test)

    assert np.allclose(preds, [4.0, 5.0])
    lower, upper = model.predict_interval(X_test, 0.80)
    assert (lower < preds).all() and (upper > preds).all()


def _synthetic_linear_data(n=200, n_features=3, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, n_features)), columns=[f"x{i}" for i in range(n_features)])
    true_coef = np.array([1.5, -2.0, 0.5])
    y = pd.Series(X.to_numpy() @ true_coef + rng.normal(scale=0.1, size=n))
    return X, y


def test_ols_recovers_near_zero_residual_on_linear_data():
    X, y = _synthetic_linear_data()
    model = OLSModel().fit(X, y)
    preds = model.predict(X)

    assert mean_abs_error(y, preds) < 0.2
    assert model.residual_std_ < 0.2


def mean_abs_error(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


@pytest.mark.parametrize("model_cls", [RidgeModel, LassoModel])
def test_tuned_linear_models_pick_alpha_from_grid_via_walk_forward(model_cls):
    dates = pd.date_range("2000-01-01", periods=400, freq="D")
    X, y = _synthetic_linear_data(n=400)
    X.index = dates
    y.index = dates

    model = model_cls(walk_forward_step=pd.DateOffset(days=60))
    model.fit(X, y)

    assert model.best_params_["alpha"] in model.alpha_grid
    preds = model.predict(X)
    assert mean_abs_error(y, preds) < 1.0  # loose bound -- just proves it fit something sane


@pytest.mark.parametrize("model_cls", [RandomForestModel, XGBoostModel])
def test_tree_models_fit_predict_and_interval_via_walk_forward(model_cls):
    dates = pd.date_range("2000-01-01", periods=400, freq="D")
    X, y = _synthetic_linear_data(n=400)
    X.index = dates
    y.index = dates

    model = model_cls(walk_forward_step=pd.DateOffset(days=60))
    model.fit(X, y)

    assert model.best_params_ is not None
    preds = model.predict(X)
    assert mean_abs_error(y, preds) < 1.0

    lower, upper = model.predict_interval(X, 0.80)
    assert (upper >= lower).all()


def test_neural_network_fits_and_produces_ordered_intervals():
    dates = pd.date_range("2000-01-01", periods=400, freq="D")
    X, y = _synthetic_linear_data(n=400)
    X.index = dates
    y.index = dates

    model = NeuralNetworkModel(walk_forward_step=pd.DateOffset(days=60))
    model.fit(X, y)

    assert model.best_params_["learning_rate"] in [1e-2, 1e-3, 1e-4]
    assert model.best_params_["dropout"] in [0, 0.1, 0.2]

    preds = model.predict(X)
    assert mean_abs_error(y, preds) < 2.0  # loose bound -- proves it learned something, not exact fit

    for level in [0.5, 0.8, 0.95]:
        lower, upper = model.predict_interval(X, level)
        assert (upper >= lower).all()

    with pytest.raises(ValueError):
        model.predict_interval(X, 0.99)
