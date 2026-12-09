"""Tests for baseline forecasting models."""

import numpy as np
import pandas as pd
import pytest

from demand_forecast.models.baselines import (
    LinearTrendForecaster,
    NaiveForecaster,
    SeasonalNaiveForecaster,
)


def test_naive_fit_and_predict():
    model = NaiveForecaster().fit(
        pd.DataFrame(index=range(3)),
        pd.Series([10.0, 20.0, 30.0]),
    )

    np.testing.assert_array_equal(model.predict(pd.DataFrame(index=range(2))), [30.0, 30.0])


def test_naive_recursive_uses_latest_supplied_history():
    model = NaiveForecaster().fit(pd.DataFrame(), pd.Series([10.0, 20.0, 30.0]))
    history = pd.DataFrame({"total_revenue": [10.0, 20.0, 45.0]})

    result = model.predict_recursive(3, history)

    np.testing.assert_array_equal(result, [45.0, 45.0, 45.0])


@pytest.mark.parametrize("values", [[], [1.0, np.nan], [1.0, np.inf], ["bad"]])
def test_naive_fit_rejects_empty_or_non_finite_target(values):
    model = NaiveForecaster()
    with pytest.raises(ValueError, match="training target"):
        model.fit(pd.DataFrame(), pd.Series(values))
    assert not model.is_fitted


def test_naive_recursive_requires_fitted_model_and_valid_history():
    model = NaiveForecaster()
    history = pd.DataFrame({"total_revenue": [1.0]})
    with pytest.raises(ValueError, match="fitted"):
        model.predict_recursive(1, history)

    model.fit(pd.DataFrame(), pd.Series([1.0]))
    with pytest.raises(ValueError, match="positive integer"):
        model.predict_recursive(0, history)
    with pytest.raises(ValueError, match="missing target column"):
        model.predict_recursive(1, pd.DataFrame({"other": [1.0]}))
    with pytest.raises(ValueError, match="history target"):
        model.predict_recursive(1, pd.DataFrame({"total_revenue": [np.nan]}))


def test_seasonal_naive_fit_predict_and_recursive_history():
    model = SeasonalNaiveForecaster(seasonality=4).fit(
        pd.DataFrame(),
        pd.Series(np.arange(1.0, 9.0)),
    )
    history = pd.DataFrame({"total_revenue": np.arange(101.0, 109.0)})

    np.testing.assert_array_equal(
        model.predict(pd.DataFrame(index=range(6))),
        [5.0, 6.0, 7.0, 8.0, 5.0, 6.0],
    )
    np.testing.assert_array_equal(
        model.predict_recursive(6, history),
        [105.0, 106.0, 107.0, 108.0, 105.0, 106.0],
    )


def test_seasonal_recursive_uses_new_actual_history_at_next_origin():
    model = SeasonalNaiveForecaster(seasonality=3).fit(pd.DataFrame(), pd.Series([1.0, 2.0, 3.0]))
    first_origin = pd.DataFrame({"total_revenue": [10.0, 20.0, 30.0]})
    second_origin = pd.DataFrame({"total_revenue": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]})

    first = model.predict_recursive(3, first_origin)
    second = model.predict_recursive(3, second_origin)

    np.testing.assert_array_equal(first, [10.0, 20.0, 30.0])
    np.testing.assert_array_equal(second, [40.0, 50.0, 60.0])


@pytest.mark.parametrize("seasonality", [0, -1, True, 1.5])
def test_seasonal_naive_rejects_invalid_seasonality(seasonality):
    with pytest.raises(ValueError, match="seasonality"):
        SeasonalNaiveForecaster(seasonality=seasonality)


def test_seasonal_naive_rejects_insufficient_training_or_recursive_history():
    model = SeasonalNaiveForecaster(seasonality=4)
    with pytest.raises(ValueError, match="at least 4"):
        model.fit(pd.DataFrame(), pd.Series([1.0, 2.0, 3.0]))
    assert not model.is_fitted

    model.fit(pd.DataFrame(), pd.Series([1.0, 2.0, 3.0, 4.0]))
    with pytest.raises(ValueError, match="at least 4 observations"):
        model.predict_recursive(1, pd.DataFrame({"total_revenue": [1.0, 2.0, 3.0]}))


def test_seasonal_recursive_rejects_unfitted_model():
    with pytest.raises(ValueError, match="fitted"):
        SeasonalNaiveForecaster().predict_recursive(
            1, pd.DataFrame({"total_revenue": np.arange(12.0)})
        )


def test_linear_trend_fits_and_predicts_from_training_end():
    model = LinearTrendForecaster().fit(pd.Series([2.0, 4.0, 6.0]))

    np.testing.assert_allclose(model.predict(2), [8.0, 10.0])
    np.testing.assert_allclose(model.predict(2, start_t=0), [2.0, 4.0])


@pytest.mark.parametrize("values", [[], [1.0], [1.0, np.nan], [1.0, np.inf]])
def test_linear_trend_rejects_insufficient_or_invalid_training_data(values):
    model = LinearTrendForecaster()
    with pytest.raises(ValueError):
        model.fit(pd.Series(values))
    assert not model.is_fitted


def test_linear_trend_rejects_invalid_horizon_and_start_index():
    model = LinearTrendForecaster().fit(pd.Series([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="positive integer"):
        model.predict(0)
    with pytest.raises(ValueError, match="start_t"):
        model.predict(1, start_t=-1)
