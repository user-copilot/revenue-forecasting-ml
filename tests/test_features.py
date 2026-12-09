"""Tests for configurable lagged and rolling feature creation."""

import pandas as pd

from demand_forecast.config import config
from demand_forecast.data.features import create_lagged_features, create_rolling_features


def sample_data() -> pd.DataFrame:
    """Return a small deterministic monthly target series."""
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=6, freq="MS"),
            "total_revenue": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        }
    )


def test_lag_features_use_configured_defaults() -> None:
    result = create_lagged_features(sample_data())
    for lag in config.features.lags:
        assert f"total_revenue_lag_{lag}" in result.columns
    assert result.loc[2, "total_revenue_lag_1"] == 20.0


def test_lag_features_accept_explicit_lags() -> None:
    result = create_lagged_features(sample_data(), lags=[2])
    assert "total_revenue_lag_2" in result.columns
    assert "total_revenue_lag_1" not in result.columns
    assert result.loc[2, "total_revenue_lag_2"] == 10.0


def test_rolling_features_use_configured_defaults() -> None:
    result = create_rolling_features(sample_data())
    for window in config.features.rolling_windows:
        for function in config.features.rolling_functions:
            assert f"total_revenue_rolling_{window}_{function}" in result.columns
    assert result.loc[2, "total_revenue_rolling_3_mean"] == 15.0


def test_rolling_features_accept_explicit_windows_and_functions() -> None:
    result = create_rolling_features(sample_data(), windows=[2], functions=["mean"])
    assert "total_revenue_rolling_2_mean" in result.columns
    assert "total_revenue_rolling_2_std" not in result.columns
    assert result.loc[2, "total_revenue_rolling_2_mean"] == 15.0
