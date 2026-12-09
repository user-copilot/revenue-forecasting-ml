"""
Baseline forecasting models.

Implements Naive and Seasonal Naive baselines for time series forecasting.
"""

import numpy as np
import pandas as pd


def _validated_target(values: pd.Series, name: str = "target") -> np.ndarray:
    """Return a non-empty, finite numeric target array."""
    if values.empty:
        raise ValueError(f"{name} must contain at least one observation")
    numeric = np.asarray(pd.to_numeric(values, errors="coerce"), dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError(f"{name} must contain only finite numeric values")
    return numeric


def _validated_horizon(horizon: int) -> None:
    """Validate a positive integer forecast horizon."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")


def _history_values(history_df: pd.DataFrame, target_col: str) -> np.ndarray:
    """Extract and validate the target history used at a forecast origin."""
    if target_col not in history_df.columns:
        raise ValueError(f"History is missing target column '{target_col}'")
    return _validated_target(history_df[target_col], "history target")


class NaiveForecaster:
    """
    Naive forecast: predicts the last observed value for all horizons.
    """

    def __init__(self):
        self.last_value: float | None = None
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "NaiveForecaster":
        """Store the last observed value after validating the training target."""
        self.is_fitted = False
        self.last_value = None
        values = _validated_target(y, "training target")
        self.last_value = float(values[-1])
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict the fitted last value for every supplied row."""
        if not self.is_fitted or self.last_value is None:
            raise ValueError("Model must be fitted before prediction")
        return np.full(len(X), self.last_value, dtype=float)

    def predict_recursive(
        self,
        horizon: int,
        history_df: pd.DataFrame,
        target_col: str = "total_revenue",
        future_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        """
        Predict from the latest actual value available at this forecast origin.

        The supplied history may include actuals from completed final-test
        blocks. Those values take precedence over the original fit endpoint.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before recursive prediction")
        _validated_horizon(horizon)
        history = _history_values(history_df, target_col)
        return np.full(horizon, float(history[-1]), dtype=float)


class SeasonalNaiveForecaster:
    """
    Seasonal Naive forecast: predicts the value from the same season last year.

    For monthly data with yearly seasonality, uses lag-12.
    """

    def __init__(self, seasonality: int = 12):
        if isinstance(seasonality, bool) or not isinstance(seasonality, int) or seasonality < 1:
            raise ValueError("seasonality must be a positive integer")
        self.seasonality = seasonality
        self.seasonal_values: np.ndarray | None = None
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SeasonalNaiveForecaster":
        """Store the last seasonal cycle after validating training data."""
        self.is_fitted = False
        self.seasonal_values = None
        values = _validated_target(y, "training target")
        if len(values) < self.seasonality:
            raise ValueError(f"Need at least {self.seasonality} observations for seasonal naive")
        self.seasonal_values = values[-self.seasonality :].copy()
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict by cycling through the last seasonal values from fit."""
        if not self.is_fitted or self.seasonal_values is None:
            raise ValueError("Model must be fitted before prediction")

        horizon = len(X)
        n_cycles = int(np.ceil(horizon / self.seasonality))
        return np.tile(self.seasonal_values, n_cycles)[:horizon].astype(float)

    def predict_recursive(
        self,
        horizon: int,
        history_df: pd.DataFrame,
        target_col: str = "total_revenue",
        future_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        """
        Forecast recursively from the seasonal values available at this origin.

        Predictions are appended to a temporary history so horizons longer
        than one season remain well-defined. Actuals from completed test blocks
        are supplied through history_df on the next forecast origin.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before recursive prediction")
        _validated_horizon(horizon)
        history = _history_values(history_df, target_col)
        if len(history) < self.seasonality:
            raise ValueError(
                f"History must contain at least {self.seasonality} observations "
                "for seasonal recursive prediction"
            )

        working_history = history.tolist()
        predictions: list[float] = []
        for _ in range(horizon):
            prediction = float(working_history[-self.seasonality])
            predictions.append(prediction)
            working_history.append(prediction)
        return np.asarray(predictions, dtype=float)


class LinearTrendForecaster:
    """
    Linear trend baseline: fits OLS on time index and extrapolates.

    Included for completeness but not in the 4-model spec.
    """

    def __init__(self):
        self.slope: float | None = None
        self.intercept: float | None = None
        self.n_observations = 0
        self.is_fitted = False

    def fit(self, y: pd.Series) -> "LinearTrendForecaster":
        """Fit a linear trend using OLS on at least two finite observations."""
        self.is_fitted = False
        self.slope = None
        self.intercept = None
        self.n_observations = 0
        values = _validated_target(y, "training target")
        if len(values) < 2:
            raise ValueError("At least two observations are required to fit a linear trend")

        time_index = np.arange(len(values), dtype=float)
        time_mean = float(time_index.mean())
        value_mean = float(values.mean())
        denominator = float(np.sum((time_index - time_mean) ** 2))
        self.slope = float(np.sum((time_index - time_mean) * (values - value_mean)) / denominator)
        self.intercept = float(value_mean - self.slope * time_mean)
        self.n_observations = len(values)
        self.is_fitted = True
        return self

    def predict(self, horizon: int, start_t: int | None = None) -> np.ndarray:
        """Predict the fitted linear trend for the requested future indices."""
        if not self.is_fitted or self.slope is None or self.intercept is None:
            raise ValueError("Model must be fitted before prediction")
        _validated_horizon(horizon)

        if start_t is None:
            start_t = self.n_observations
        if isinstance(start_t, bool) or not isinstance(start_t, int) or start_t < 0:
            raise ValueError("start_t must be a non-negative integer")

        future_index = np.arange(start_t, start_t + horizon, dtype=float)
        return self.intercept + self.slope * future_index
