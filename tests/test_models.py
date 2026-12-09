"""Tests for the Ridge and Gradient Boosting forecasters."""

import numpy as np
import pandas as pd
import pytest

from demand_forecast.models.gb import GBForecaster
from demand_forecast.models.ridge import RidgeForecaster


@pytest.fixture
def training_data():
    X = pd.DataFrame(
        {
            "trend": np.arange(1.0, 13.0),
            "season": np.tile([0.0, 1.0, 0.0], 4),
        }
    )
    y = pd.Series(10.0 + 2.5 * X["trend"] + 3.0 * X["season"])
    return X, y


@pytest.mark.parametrize(
    "factory",
    [
        lambda: RidgeForecaster(alphas=[0.1, 1.0], cv=3),
        lambda: GBForecaster(params={"n_estimators": 10, "max_depth": 2}),
    ],
    ids=["ridge", "gradient-boosting"],
)
def test_models_fit_predict_and_align_feature_columns(factory, training_data):
    X, y = training_data
    model = factory().fit(X, y)

    prediction_X = X.assign(ignored=99.0)[["season", "ignored"]]
    predictions = model.predict(prediction_X)
    assert predictions.shape == (len(X),)
    assert np.isfinite(predictions).all()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: RidgeForecaster(alphas=[0.1, 1.0], cv=3),
        lambda: GBForecaster(params={"n_estimators": 10, "max_depth": 2}),
    ],
    ids=["ridge", "gradient-boosting"],
)
def test_models_reject_prediction_before_fit(factory, training_data):
    X, _ = training_data
    model = factory()
    with pytest.raises(ValueError, match="fitted"):
        model.predict(X)


@pytest.mark.parametrize(
    "bad_X,bad_y,message",
    [
        (pd.DataFrame(), pd.Series([1.0, 2.0]), "at least one row"),
        (pd.DataFrame({"x": [1.0, 2.0]}), pd.Series([1.0]), "same number"),
        (pd.DataFrame({"x": [1.0, np.nan]}), pd.Series([1.0, 2.0]), "finite"),
        (pd.DataFrame({"x": [1.0, np.inf]}), pd.Series([1.0, 2.0]), "finite"),
        (pd.DataFrame({"x": ["bad", "data"]}), pd.Series([1.0, 2.0]), "numeric"),
        (pd.DataFrame({"x": [1.0, 2.0]}), pd.Series([1.0, np.nan]), "finite"),
    ],
)
@pytest.mark.parametrize(
    "factory",
    [
        lambda: RidgeForecaster(alphas=[0.1], cv=2),
        lambda: GBForecaster(params={"n_estimators": 5}),
    ],
    ids=["ridge", "gradient-boosting"],
)
def test_models_reject_invalid_training_data(factory, bad_X, bad_y, message):
    model = factory()
    with pytest.raises(ValueError, match=message):
        model.fit(bad_X, bad_y)
    assert not model.is_fitted


@pytest.mark.parametrize(
    "factory",
    [
        lambda: RidgeForecaster(alphas=[0.1, 1.0], cv=3),
        lambda: GBForecaster(params={"n_estimators": 10, "max_depth": 2}),
    ],
    ids=["ridge", "gradient-boosting"],
)
def test_failed_refit_preserves_previous_fitted_model(factory, training_data):
    X, y = training_data
    model = factory().fit(X, y)
    before = model.predict(X)

    with pytest.raises(ValueError, match="finite"):
        model.fit(X, pd.Series([np.nan] * len(y)))

    assert model.is_fitted
    np.testing.assert_allclose(model.predict(X), before)


def test_ridge_exposes_alpha_coefficients_and_importance(training_data):
    X, y = training_data
    model = RidgeForecaster(alphas=[0.01, 0.1, 1.0], cv=3).fit(X, y)

    assert model.get_best_alpha() in {0.01, 0.1, 1.0}
    coefficients = model.get_coefficients()
    importance = model.get_feature_importance()
    assert list(coefficients.index) == list(X.columns)
    assert importance.is_monotonic_decreasing
    assert set(importance.index) == set(X.columns)


def test_gb_exposes_feature_importance_and_copied_params(training_data):
    X, y = training_data
    params = {"n_estimators": 10, "max_depth": 2}
    model = GBForecaster(params=params).fit(X, y)

    params["n_estimators"] = 999
    importance = model.get_feature_importance()
    assert model.get_params()["n_estimators"] == 10
    assert importance.is_monotonic_decreasing
    assert set(importance.index) == set(X.columns)


def test_model_diagnostics_reject_unfitted_models():
    ridge = RidgeForecaster(alphas=[0.1], cv=2)
    gb = GBForecaster(params={"n_estimators": 5})

    with pytest.raises(ValueError, match="fitted"):
        ridge.get_best_alpha()
    with pytest.raises(ValueError, match="fitted"):
        ridge.get_coefficients()
    with pytest.raises(ValueError, match="fitted"):
        gb.get_feature_importance()


@pytest.mark.parametrize("cv", [0, 1, True, 2.5])
def test_ridge_rejects_invalid_cv(cv):
    with pytest.raises(ValueError, match="cv"):
        RidgeForecaster(cv=cv)


@pytest.mark.parametrize("alphas", [[], [0.0], [-1.0], [np.inf]])
def test_ridge_rejects_invalid_alphas(alphas):
    with pytest.raises(ValueError, match="alphas"):
        RidgeForecaster(alphas=alphas)


def test_ridge_uses_expanding_time_series_cv_and_pipeline_scaling(training_data):
    from sklearn.model_selection import TimeSeriesSplit

    X, y = training_data
    model = RidgeForecaster(alphas=[0.1, 1.0], cv=3)
    search = model._create_search()

    assert isinstance(search.cv, TimeSeriesSplit)
    assert search.cv.n_splits == 3
    assert "ridge__alpha" in search.param_grid
    assert list(search.estimator.named_steps) == ["scaler", "ridge"]

    # Every validation fold is strictly later than its training fold.
    for train_idx, valid_idx in search.cv.split(X):
        assert train_idx.max() < valid_idx.min()

    model.fit(X, y)
    assert model.get_best_alpha() in {0.1, 1.0}
    assert model.pipeline is not None
    assert model.pipeline.named_steps["scaler"].n_samples_seen_ == len(X)
