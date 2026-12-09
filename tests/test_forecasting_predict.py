"""Regression tests for the final recursive forecasting path."""

import numpy as np
import pandas as pd
import pytest

from demand_forecast.config import config
from demand_forecast.data.features import create_promotion_features, prepare_features
from demand_forecast.data.generate import generate_clean_data
from demand_forecast.forecasting.predict import (
    aggregate_annual,
    aggregate_quarterly,
    generate_monthly_forecast,
    run_final_forecast,
)
from demand_forecast.models.gb import GBForecaster
from demand_forecast.models.ridge import RidgeForecaster


class SpyModel:
    """Return deterministic forecasts and retain the features received."""

    def __init__(self):
        self.calls = []

    def fit(self, X, y):
        """Accept training data without fitting a real estimator."""
        return self

    def predict(self, X):
        self.calls.append(X.iloc[0].to_dict())
        return np.array([1000.0 + len(self.calls)])


@pytest.fixture
def forecast_data():
    """Build the project's standard synthetic history and future rows."""
    df, _ = generate_clean_data(config.data)
    historical = df[df["is_historical"] == 1].copy()
    future = df[df["is_forecast"] == 1].copy()
    feature_names = prepare_features(historical).feature_names
    return historical, future, feature_names


def test_promo_lead_feature_uses_next_calendar_month_without_future_context():
    """The next-month promotion flag is correct for isolated rows and year-end."""
    months = pd.DataFrame({"month": [1, 2, 10, 11, 12]})

    result = create_promotion_features(months)

    expected = [int(((month % 12) + 1) in config.data.promo_months) for month in months["month"]]
    assert result["promo_lead_1"].tolist() == expected
    assert result["promo_lead_1"].dtype == int

    # A single row must produce the same answer as the corresponding row
    # in a longer calendar; it must not depend on shift(-1) context.
    for index, _month in enumerate(months["month"]):
        isolated = create_promotion_features(months.iloc[[index]].copy())
        assert isolated["promo_lead_1"].iloc[0] == expected[index]


def test_recursive_forecast_feeds_predictions_into_lag_features(forecast_data):
    historical, future, feature_names = forecast_data
    model = SpyModel()

    result = generate_monthly_forecast(model, historical, future, feature_names, horizon=3)

    lag_1 = "total_revenue_lag_1"
    assert result["forecast"].tolist() == [1001.0, 1002.0, 1003.0]
    assert model.calls[0][lag_1] == pytest.approx(historical["total_revenue"].iloc[-1])
    assert model.calls[1][lag_1] == pytest.approx(1001.0)
    assert model.calls[2][lag_1] == pytest.approx(1002.0)


def test_recursive_forecast_preserves_future_calendar_features(forecast_data):
    historical, future, feature_names = forecast_data
    model = SpyModel()

    generate_monthly_forecast(model, historical, future, feature_names, horizon=3)

    for column in ("working_days_ua", "is_wartime", "holiday_count"):
        actual = [call[column] for call in model.calls]
        expected = future[column].iloc[:3].tolist()
        assert actual == expected

    expected_promo_lead = [
        int(((int(month) % 12) + 1) in config.data.promo_months)
        for month in future["date"].dt.month.iloc[:3]
    ]
    assert [int(call["promo_lead_1"]) for call in model.calls] == expected_promo_lead


def test_recursive_forecast_rejects_horizon_beyond_future_rows(forecast_data):
    historical, future, feature_names = forecast_data
    model = SpyModel()

    with pytest.raises(ValueError, match="exceeds available future rows"):
        generate_monthly_forecast(model, historical, future, feature_names, horizon=len(future) + 1)


def test_recursive_forecast_rejects_non_positive_horizon(forecast_data):
    historical, future, feature_names = forecast_data
    model = SpyModel()

    with pytest.raises(ValueError, match="at least 1"):
        generate_monthly_forecast(model, historical, future, feature_names, horizon=0)


def test_run_final_forecast_uses_recursive_path_and_aggregates(forecast_data):
    historical, future, _ = forecast_data
    full_data = pd.concat([historical, future], ignore_index=True)
    model = SpyModel()

    result = run_final_forecast(
        full_data,
        model_factory=lambda: model,
        model_name="spy",
    )

    assert result.monthly_forecast["forecast"].tolist() == [
        float(value) for value in range(1001, 1015)
    ]
    assert len(result.monthly_forecast) == 14
    assert model.calls[1]["total_revenue_lag_1"] == pytest.approx(1001.0)
    assert model.calls[2]["total_revenue_lag_1"] == pytest.approx(1002.0)
    assert len(result.quarterly_forecast) == 5
    assert len(result.annual_forecast) == 2


@pytest.mark.parametrize("model_class", [GBForecaster, RidgeForecaster])
def test_model_recursive_methods_use_future_drivers_and_prior_predictions(
    forecast_data, monkeypatch, model_class
):
    historical, future, _ = forecast_data
    future_with_actuals = future.copy()
    future_with_actuals["total_revenue"] = np.arange(len(future)) + 5_000_000

    model = model_class()
    model.is_fitted = True
    calls = []

    def spy_predict(features):
        calls.append(features.iloc[0].to_dict())
        return np.array([1000.0 + len(calls)])

    monkeypatch.setattr(model, "predict", spy_predict)

    predictions = model.predict_recursive(3, historical, future_df=future_with_actuals)

    assert predictions.tolist() == [1001.0, 1002.0, 1003.0]
    assert calls[1]["total_revenue_lag_1"] == pytest.approx(1001.0)
    assert calls[2]["total_revenue_lag_1"] == pytest.approx(1002.0)

    for column in ("working_days_ua", "is_wartime", "holiday_count"):
        assert [call[column] for call in calls] == future_with_actuals[column].iloc[:3].tolist()


@pytest.mark.parametrize("model_class", [GBForecaster, RidgeForecaster])
def test_model_recursive_methods_require_future_rows(forecast_data, model_class):
    historical, _, _ = forecast_data
    model = model_class()
    model.is_fitted = True

    with pytest.raises(ValueError, match="future_df is required"):
        model.predict_recursive(1, historical)


def test_forecast_aggregates_mark_partial_calendar_periods():
    monthly = pd.DataFrame(
        {
            "date": pd.date_range("2026-11-01", periods=14, freq="MS"),
            "forecast": np.arange(1.0, 15.0),
        }
    )

    quarterly = aggregate_quarterly(monthly)
    annual = aggregate_annual(monthly)

    assert quarterly["months_in_period"].tolist() == [2, 3, 3, 3, 3]
    assert quarterly["is_complete_period"].tolist() == [False, True, True, True, True]
    assert quarterly["period_status"].tolist() == [
        "partial",
        "complete",
        "complete",
        "complete",
        "complete",
    ]
    assert annual["months_in_period"].tolist() == [2, 12]
    assert annual["is_complete_period"].tolist() == [False, True]
    assert annual["period_status"].tolist() == ["partial", "complete"]
    assert quarterly["quarterly_forecast"].sum() == pytest.approx(monthly["forecast"].sum())
    assert annual["annual_forecast"].sum() == pytest.approx(monthly["forecast"].sum())
