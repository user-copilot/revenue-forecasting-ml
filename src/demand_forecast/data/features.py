"""
Feature engineering for demand forecasting.

Creates features available at forecast time only. No target-derived features,
no synthetic generator internals, no future information leakage.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from demand_forecast.config import config


@dataclass(frozen=True)
class FeatureSet:
    """Container for engineered features and metadata."""

    X: pd.DataFrame
    y: pd.Series
    feature_names: list[str]
    dates: pd.Series


def create_lagged_features(
    df: pd.DataFrame,
    target_col: str = "total_revenue",
    lags: list[int] | None = None,
) -> pd.DataFrame:
    """
    Create lagged target features.

    Args:
        df: DataFrame with target column, sorted by date
        target_col: Name of target column
        lags: List of lag periods (months)

    Returns:
        DataFrame with lag columns added
    """
    if lags is None:
        lags = config.features.lags

    df = df.copy()
    for lag in lags:
        df[f"{target_col}_lag_{lag}"] = df[target_col].shift(lag)

    return df


def create_rolling_features(
    df: pd.DataFrame,
    target_col: str = "total_revenue",
    windows: list[int] | None = None,
    functions: list[str] | None = None,
) -> pd.DataFrame:
    """
    Create rolling window statistics on target.

    Uses shift(1) to prevent leakage - rolling stats computed only on
    data available at forecast origin.

    Args:
        df: DataFrame with target column, sorted by date
        target_col: Name of target column
        windows: List of window sizes
        functions: List of aggregation functions

    Returns:
        DataFrame with rolling feature columns added
    """
    if windows is None:
        windows = config.features.rolling_windows
    if functions is None:
        functions = config.features.rolling_functions

    df = df.copy()
    for window in windows:
        rolled = df[target_col].rolling(window=window, min_periods=1)
        for func in functions:
            col_name = f"{target_col}_rolling_{window}_{func}"
            df[col_name] = getattr(rolled, func)().shift(1)

    return df


def create_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create calendar-based features available at forecast time.

    All features computable from date alone - no external data needed.
    """
    df = df.copy()
    dates = pd.to_datetime(df["date"])

    df["month"] = dates.dt.month
    df["quarter"] = dates.dt.quarter
    df["year"] = dates.dt.year
    df["is_quarter_end"] = dates.dt.is_quarter_end.astype(int)
    df["is_year_end"] = dates.dt.is_year_end.astype(int)
    df["days_in_month"] = dates.dt.days_in_month

    # Cyclical encoding for month
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    return df


def create_promotion_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create promotion calendar features.

    Promotion schedule is fixed: Mar, Jun, Sep, Nov.
    Future promotion months are known in advance.
    """
    df = df.copy()

    # Current month is promo month
    df["is_promo_month"] = df["month"].isin(config.data.promo_months).astype(int)

    # Lagged promotion indicator (known from calendar)
    df["promo_lag_1"] = df["is_promo_month"].shift(1)
    df["promo_lag_2"] = df["is_promo_month"].shift(2)

    # Lead promotion indicator (next calendar month is promo).
    # Derive it from the calendar so it remains correct even when only a
    # single future row is supplied during recursive forecasting.
    next_month = (df["month"] % 12) + 1
    df["promo_lead_1"] = next_month.isin(config.data.promo_months).astype(int)

    return df


def create_working_day_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create Ukrainian working day features.

    Working days are computable from calendar rules (pre-war vs wartime).
    Future working days are known in advance.
    """
    df = df.copy()

    # Working days (already in data, computable for future)
    df["working_days_ua"] = df["working_days_ua"]

    # Wartime indicator (known from date)
    df["is_wartime"] = df["is_wartime"]

    # Holiday count (known from calendar)
    df["holiday_count"] = df["holiday_count"]

    # Working day deviation from reference
    df["working_days_dev"] = df["working_days_ua"] - config.data.reference_working_days

    return df


def create_trend_phase_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create trend phase indicator features.

    Phase boundaries are fixed and known: Growth, Decline, Recovery, Forecast.
    """
    df = df.copy()

    # Phase as categorical (one-hot)
    phase_dummies = pd.get_dummies(df["trend_phase"], prefix="phase")
    df = pd.concat([df, phase_dummies], axis=1)

    # Months elapsed in current phase
    df["months_in_phase"] = (
        df.groupby((df["trend_phase"] != df["trend_phase"].shift()).cumsum()).cumcount() + 1
    )

    # Phase progress (0-1)
    phase_lengths = {
        "growth": 37,
        "decline": 32,
        "recovery": 25,
        "forecast": 14,
    }
    df["phase_progress"] = df.apply(
        lambda row: row["months_in_phase"] / phase_lengths.get(row["trend_phase"], 1), axis=1
    )

    return df


def prepare_features(
    df: pd.DataFrame,
    target_col: str = "total_revenue",
    include_lags: bool = True,
    include_rolling: bool = True,
) -> FeatureSet:
    """
    Full feature engineering pipeline.

    Args:
        df: Clean dataset with all base columns
        target_col: Target variable name
        include_lags: Whether to create lagged features
        include_rolling: Whether to create rolling features

    Returns:
        FeatureSet with X, y, feature names, and dates
    """
    # Start with base features available at forecast time
    df = df.copy()

    # Calendar features (always available)
    df = create_calendar_features(df)

    # Promotion features (fixed calendar)
    df = create_promotion_features(df)

    # Working day features (computable from calendar)
    df = create_working_day_features(df)

    # Trend phase features (fixed boundaries)
    df = create_trend_phase_features(df)

    # Lagged target features (available from history)
    if include_lags:
        df = create_lagged_features(df, target_col)

    # Rolling target features (available from history, shifted)
    if include_rolling:
        df = create_rolling_features(df, target_col)

    # Define feature columns (exclude target, identity, and leakage columns)
    exclude_cols = {
        "date",
        target_col,
        "is_historical",
        "is_forecast",
        # Target-derived / leakage
        "gross_profit",
        "gross_margin",
        "romi",
        "profit_margin",
        "marketing_efficiency",
        "marketing_component",
        "noise_component",
        "natural_outlier_flag",
        "natural_outlier_effect",
        "noise_sigma",
        # Synthetic generator internals
        "trend_component",
        "seasonal_component",
        "promo_component",
        "working_day_component",
        "forecast_signal",
        "trend_phase",  # Already encoded as dummies
        # Trend phase derived features - excluded from model inputs per spec
        "phase_growth",
        "phase_decline",
        "phase_recovery",
        "phase_forecast",
        "months_in_phase",
        "phase_progress",
        # Marketing/ROAS - require approved business plan
        "marketing_budget",
        "roas",
    }

    feature_cols = [c for c in df.columns if c not in exclude_cols]

    # Ensure all features are numeric
    X = df[feature_cols].copy()
    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = pd.to_numeric(X[col], errors="coerce")

    # Handle any remaining NaN from lagged features at start
    X = X.fillna(0)

    y = df[target_col].copy()
    dates = df["date"].copy()

    return FeatureSet(
        X=X,
        y=y,
        feature_names=feature_cols,
        dates=dates,
    )


def prepare_future_features(
    df_historical: pd.DataFrame,
    df_future: pd.DataFrame,
    target_col: str = "total_revenue",
    n_lags: int = 12,
) -> pd.DataFrame:
    """
    Prepare features for future forecasting period.

    Uses historical data to compute lagged/rolling features for the
    first forecast steps, then recursively uses predictions.

    Args:
        df_historical: Historical data with target values
        df_future: Future scenario data (with deterministic components)
        target_col: Target column name
        n_lags: Maximum lag needed

    Returns:
        DataFrame with features for future period
    """
    # Combine historical tail with future for feature computation
    tail = df_historical.tail(n_lags)
    combined = pd.concat([tail, df_future], ignore_index=True)

    # Apply same feature engineering
    features = prepare_features(combined, target_col)

    # Return only future portion
    future_features = features.X.iloc[len(tail) :].copy()
    future_dates = features.dates.iloc[len(tail) :].copy()

    return future_features, future_dates
