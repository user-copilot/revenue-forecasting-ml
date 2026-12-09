"""
Final forecasting module for generating 14-month forecasts.

Trains selected model on all 94 historical observations and produces
monthly, quarterly, and annual forecasts.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from demand_forecast.data.features import prepare_features, prepare_future_features


@dataclass(frozen=True)
class ForecastResult:
    """Container for forecast results."""

    model_name: str
    monthly_forecast: pd.DataFrame
    quarterly_forecast: pd.DataFrame
    annual_forecast: pd.DataFrame


def train_on_full_history(
    df_historical: pd.DataFrame,
    model_factory: Callable,
    target_col: str = "total_revenue",
) -> tuple:
    """
    Train model on all 94 historical observations.

    Args:
        df_historical: All historical data (94 months)
        model_factory: Callable returning fresh model instance
        target_col: Target column name

    Returns:
        Tuple of (fitted_model, feature_names)
    """
    features = prepare_features(df_historical, target_col)
    model = model_factory()
    model.fit(features.X, features.y)
    return model, features.feature_names


def generate_monthly_forecast(
    model,
    df_historical: pd.DataFrame,
    df_future: pd.DataFrame,
    feature_names: list[str],
    horizon: int = 14,
    target_col: str = "total_revenue",
) -> pd.DataFrame:
    """
    Generate monthly forecasts for the future period.

    Uses recursive prediction for multi-step horizons since lagged
    features require previously predicted values.

    Args:
        model: Fitted model
        df_historical: Historical data (94 months)
        df_future: Future scenario data (14 months with deterministic components)
        feature_names: Feature names from training
        horizon: Forecast horizon (months)
        target_col: Target column name

    Returns:
        DataFrame with monthly forecasts.
    """
    if horizon < 1:
        raise ValueError("Forecast horizon must be at least 1")
    if horizon > len(df_future):
        raise ValueError(
            f"Forecast horizon ({horizon}) exceeds available future rows ({len(df_future)})"
        )

    predictions = []
    current_history = df_historical.copy()

    for i in range(horizon):
        # Keep the actual future row so known calendar and business drivers
        # are used for this forecast step.
        future_row = df_future.iloc[[i]].copy()
        future_row[target_col] = np.nan

        future_features, _ = prepare_future_features(current_history, future_row, target_col)
        X_next = future_features.reindex(columns=feature_names, fill_value=0)

        y_pred = float(model.predict(X_next)[0])
        predictions.append(y_pred)

        # Feed the prediction back into history for the next month's lags
        # and rolling statistics, while preserving that month's known drivers.
        history_row = future_row.copy()
        history_row[target_col] = y_pred
        history_row["is_historical"] = 1
        history_row["is_forecast"] = 0
        current_history = pd.concat([current_history, history_row], ignore_index=True)

    forecast_df = pd.DataFrame(
        {
            "date": df_future["date"].iloc[:horizon].values,
            "forecast": predictions,
        }
    )

    return forecast_df


def generate_monthly_forecast_direct(
    model,
    df_historical: pd.DataFrame,
    df_future: pd.DataFrame,
    feature_names: list[str],
    horizon: int = 14,
    target_col: str = "total_revenue",
) -> pd.DataFrame:
    """
    Generate monthly forecasts using direct prediction (all steps at once).

    Note: This assumes the model can predict all steps using features
    available at the forecast origin. For models using lagged target features,
    this requires recursive approach. This function is provided for models
    that don't use lagged target features.
    """
    # Prepare features for full future period
    future_features, future_dates = prepare_future_features(df_historical, df_future, target_col)

    # Ensure columns match training
    X_future = future_features.reindex(columns=feature_names, fill_value=0)

    # Predict all at once
    predictions = model.predict(X_future)

    forecast_df = pd.DataFrame(
        {
            "date": future_dates.values[:horizon],
            "forecast": predictions[:horizon],
        }
    )

    return forecast_df


def aggregate_quarterly(monthly_forecast: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly forecasts and identify incomplete calendar quarters."""
    df = monthly_forecast.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["quarter_period"] = df["date"].dt.to_period("Q")
    quarterly = (
        df.groupby("quarter_period")
        .agg(quarterly_forecast=("forecast", "sum"), months_in_period=("date", "nunique"))
        .reset_index()
    )
    quarterly["quarter"] = quarterly["quarter_period"].astype(str)
    quarterly["is_complete_period"] = quarterly["months_in_period"].eq(3)
    quarterly["period_status"] = np.where(quarterly["is_complete_period"], "complete", "partial")
    return quarterly[
        ["quarter", "quarterly_forecast", "months_in_period", "is_complete_period", "period_status"]
    ]


def aggregate_annual(monthly_forecast: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly forecasts and identify incomplete calendar years."""
    df = monthly_forecast.copy()
    df["date"] = pd.to_datetime(df["date"])
    annual = (
        df.assign(year=df["date"].dt.year)
        .groupby("year")
        .agg(annual_forecast=("forecast", "sum"), months_in_period=("date", "nunique"))
        .reset_index()
    )
    annual["is_complete_period"] = annual["months_in_period"].eq(12)
    annual["period_status"] = np.where(annual["is_complete_period"], "complete", "partial")
    return annual[
        ["year", "annual_forecast", "months_in_period", "is_complete_period", "period_status"]
    ]


def run_final_forecast(
    df: pd.DataFrame,
    model_factory: Callable,
    model_name: str,
    target_col: str = "total_revenue",
) -> ForecastResult:
    """
    Run complete final forecasting pipeline.

    Args:
        df: Full dataset (108 months: 94 historical + 14 future)
        model_factory: Callable returning fresh model instance
        model_name: Name of the model
        target_col: Target column name

    Returns:
        ForecastResult with monthly, quarterly, annual forecasts.
    """
    # Split data
    historical = df[df["is_historical"] == 1].copy()
    future = df[df["is_forecast"] == 1].copy()

    # Train on all historical
    model, feature_names = train_on_full_history(historical, model_factory, target_col)

    # Generate monthly forecast (recursive for lagged features)
    monthly = generate_monthly_forecast(
        model, historical, future, feature_names, horizon=14, target_col=target_col
    )

    # Aggregate
    quarterly = aggregate_quarterly(monthly)
    annual = aggregate_annual(monthly)

    return ForecastResult(
        model_name=model_name,
        monthly_forecast=monthly,
        quarterly_forecast=quarterly,
        annual_forecast=annual,
    )


def format_forecast_output(forecast: ForecastResult) -> str:
    """Format forecast results for display."""
    lines = [
        f"=== {forecast.model_name} Final Forecast ===",
        "",
        "Monthly Forecast (Nov 2026 - Dec 2027):",
        forecast.monthly_forecast.to_string(index=False),
        "",
        "Quarterly Aggregates:",
        forecast.quarterly_forecast.to_string(index=False),
        "",
        "Annual Aggregates:",
        forecast.annual_forecast.to_string(index=False),
        "",
    ]
    return "\n".join(lines)
