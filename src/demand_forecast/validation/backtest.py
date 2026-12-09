"""
Walk-forward (expanding window) validation for time series forecasting.

Implements expanding-window validation with multiple forecast horizons.
For horizons > 1, uses recursive prediction to prevent leakage.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from demand_forecast.config import config
from demand_forecast.data.features import prepare_features, prepare_future_features


@dataclass(frozen=True)
class ValidationWindow:
    """Single validation window result."""

    window_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    horizon: int
    y_true: np.ndarray
    y_pred: np.ndarray


@dataclass(frozen=True)
class HorizonResults:
    """Aggregated results for a specific forecast horizon."""

    horizon: int
    windows: list[ValidationWindow]
    n_windows: int
    metrics: dict[str, float]


@dataclass(frozen=True)
class ModelValidationResults:
    """Complete validation results for a model across all horizons."""

    model_name: str
    horizon_results: dict[int, HorizonResults]
    overall_metrics: dict[str, float]


@dataclass(frozen=True)
class FinalTestHorizonResults:
    """Metrics and observation coverage for one final-test horizon."""

    horizon: int
    metrics: dict[str, float]
    n_windows: int
    n_observations_used: int
    n_observations_unused: int


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray | None = None,
    seasonality: int = 12,
) -> dict[str, float]:
    """
    Calculate evaluation metrics.

    Args:
        y_true: Actual values
        y_pred: Predicted values
        y_train: Training target values (needed for seasonal MASE)
        seasonality: Seasonal period used to scale MASE (12 for monthly annual seasonality).

    Returns:
        Dictionary with MAE, RMSE, WAPE, MASE.
    """
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    # Exclude missing and infinite pairs consistently from every metric.
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not mask.any():
        return {"mae": np.nan, "rmse": np.nan, "wape": np.nan, "mase": np.nan}

    y_true = y_true[mask]
    y_pred = y_pred[mask]

    # MAE
    mae = float(np.mean(np.abs(y_true - y_pred)))

    # RMSE
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    # WAPE (Weighted Absolute Percentage Error)
    # Sum of absolute errors / Sum of actuals
    actual_sum = np.sum(np.abs(y_true))
    if actual_sum > 0:
        wape = float(np.sum(np.abs(y_true - y_pred)) / actual_sum)
    else:
        wape = np.nan

    # Seasonal MASE: scale by in-sample seasonal-naive errors (lag 12
    # for monthly data). Missing pairs are excluded without bridging gaps.
    if isinstance(seasonality, bool) or not isinstance(seasonality, int) or seasonality < 1:
        raise ValueError("seasonality must be a positive integer")
    if y_train is not None:
        train_values = np.asarray(y_train, dtype=float).reshape(-1)
        if len(train_values) > seasonality:
            seasonal_actual = train_values[seasonality:]
            seasonal_naive = train_values[:-seasonality]
            valid_pairs = np.isfinite(seasonal_actual) & np.isfinite(seasonal_naive)
            seasonal_errors = np.abs(seasonal_actual[valid_pairs] - seasonal_naive[valid_pairs])
            scale = float(np.mean(seasonal_errors)) if len(seasonal_errors) else np.nan
            mase = float(mae / scale) if scale > 0 and np.isfinite(scale) else np.nan
        else:
            mase = np.nan
    else:
        mase = np.nan

    return {
        "mae": mae,
        "rmse": rmse,
        "wape": wape,
        "mase": mase,
    }


def aggregate_metrics(window_metrics: list[dict[str, float]]) -> dict[str, float]:
    """Aggregate metrics across validation windows (mean)."""
    if not window_metrics:
        return {"mae": np.nan, "rmse": np.nan, "wape": np.nan, "mase": np.nan}

    keys = window_metrics[0].keys()
    aggregated = {}
    for key in keys:
        values = [m[key] for m in window_metrics if np.isfinite(m[key])]
        aggregated[key] = float(np.mean(values)) if values else np.nan
    return aggregated


def expanding_window_indices(
    n_total: int,
    initial_train: int,
    horizon: int,
    step: int = 1,
    gap: int = 0,
) -> list[tuple[int, int, int, int]]:
    """
    Generate expanding window indices.

    Args:
        n_total: Total number of observations
        initial_train: Initial training window size
        horizon: Forecast horizon
        step: Number of observations by which the forecast origin advances.
        gap: Excluded observations between the training end and test start.
             Previous complete test windows are included in the next training window.

    Returns:
        List of (train_start, train_end, test_start, test_end) tuples.
    """
    for name, value, minimum in (
        ("n_total", n_total, 1),
        ("initial_train", initial_train, 1),
        ("horizon", horizon, 1),
        ("step", step, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer greater than or equal to {minimum}")
    if isinstance(gap, bool) or not isinstance(gap, int) or gap < 0:
        raise ValueError("gap must be a non-negative integer")

    windows = []
    train_end = initial_train

    while train_end + gap + horizon <= n_total:
        train_start = 0  # Expanding window: always from start
        test_start = train_end + gap
        test_end = test_start + horizon

        windows.append((train_start, train_end, test_start, test_end))
        train_end += step + gap

    return windows


def _get_max_history_needed() -> int:
    """Get maximum history needed for lagged/rolling features."""
    max_lag = max(config.features.lags) if config.features.lags else 12
    max_window = max(config.features.rolling_windows) if config.features.rolling_windows else 12
    return max(max_lag, max_window)


def _predict_recursive_at_origin(
    model,
    history_df: pd.DataFrame,
    future_df: pd.DataFrame,
    horizon: int,
    target_col: str = "total_revenue",
) -> np.ndarray:
    """
    Generate recursive predictions from a forecast origin.

    Uses the model's predict_recursive method if available,
    otherwise predicts directly from the supplied future driver rows.
    """
    if len(future_df) < horizon:
        raise ValueError("Forecast horizon exceeds available future rows")

    if hasattr(model, "predict_recursive"):
        predictions = model.predict_recursive(horizon, history_df, target_col, future_df)
    else:
        # Fallback: direct prediction (not recursive)
        future_features, _ = prepare_future_features(
            history_df, future_df.iloc[:horizon].copy(), target_col
        )
        predictions = model.predict(future_features)

    return np.asarray(predictions, dtype=float).reshape(-1)


def run_walkforward_validation(
    df: pd.DataFrame,
    model_factory: Callable,
    model_name: str,
    horizons: list[int] | None = None,
    initial_train: int | None = None,
    gap: int = 0,
    target_col: str = "total_revenue",
) -> ModelValidationResults:
    """
    Run expanding-window walk-forward validation for multiple horizons.

    For horizon=1: direct one-step-ahead prediction at each origin.
    For horizon>1: recursive multi-step prediction at each origin,
    using only historical data available at that origin.

    Args:
        df: Development-period data only; its actual length determines the windows.
        model_factory: Callable that returns a fresh model instance
        model_name: Name of the model
        horizons: Positive forecast horizons to evaluate
        initial_train: Initial training window size
        gap: Non-negative gap between train and test
        target_col: Target column name

    Returns:
        ModelValidationResults with per-horizon and overall metrics.

    Raises:
        ValueError: If the input data or validation parameters are invalid,
            or if there is not enough history for a complete window.
    """
    if df.empty:
        raise ValueError("Development data must contain at least one observation")
    required_columns = {"date", target_col}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Development data is missing required columns: {sorted(missing_columns)}")
    if df["date"].isna().any() or not df["date"].is_monotonic_increasing:
        raise ValueError("Development dates must be non-null and sorted in ascending order")
    if df["date"].duplicated().any():
        raise ValueError("Development dates must be unique")
    target_values = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(target_values).all():
        raise ValueError(f"Development target '{target_col}' must contain only finite values")
    if not callable(model_factory):
        raise ValueError("model_factory must be callable")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")

    if horizons is None:
        horizons = [1, 3, 12]
    if not horizons:
        raise ValueError("horizons must contain at least one positive integer")
    if len(set(horizons)) != len(horizons):
        raise ValueError("horizons must not contain duplicates")
    if any(isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in horizons):
        raise ValueError("every horizon must be a positive integer")

    if initial_train is None:
        initial_train = config.validation.initial_train_size
    if isinstance(initial_train, bool) or not isinstance(initial_train, int) or initial_train < 1:
        raise ValueError("initial_train must be a positive integer")
    if isinstance(gap, bool) or not isinstance(gap, int) or gap < 0:
        raise ValueError("gap must be a non-negative integer")

    dev_size = len(df)
    horizon_results = {}

    for horizon in horizons:
        # Approved methodology: non-overlapping test windows, step equals horizon.
        windows = expanding_window_indices(
            n_total=dev_size,
            initial_train=initial_train,
            horizon=horizon,
            step=horizon,
            gap=gap,
        )
        if not windows:
            minimum_size = initial_train + gap + horizon
            raise ValueError(
                f"Development data has {dev_size} observations; at least "
                f"{minimum_size} are required for horizon={horizon}, "
                f"initial_train={initial_train}, gap={gap}"
            )

        validation_windows = []

        for window_id, (train_start, train_end, test_start, test_end) in enumerate(windows):
            # Training data (expanding window from start)
            train_df = df.iloc[train_start:train_end].copy()

            # Test data (actuals for evaluation)
            test_df = df.iloc[test_start:test_end].copy()
            y_true = test_df[target_col].values[:horizon]

            if len(y_true) != horizon:
                raise RuntimeError("Generated validation window does not contain a full horizon")

            # Fit model on training data
            model = model_factory()
            features_train = prepare_features(train_df, target_col)
            model.fit(features_train.X, features_train.y)

            # Generate predictions
            if horizon == 1:
                # Direct one-step-ahead: prepare features for test period
                # Combine train tail with test for feature computation
                needed_history = _get_max_history_needed()
                combined = pd.concat([train_df.tail(needed_history), test_df], ignore_index=True)
                features_test = prepare_features(combined, target_col)
                X_test = features_test.X.iloc[needed_history : needed_history + 1]
                y_pred = model.predict(X_test)
            else:
                # Recursive multi-step: predict horizon steps from forecast origin
                # Use only training data as history
                y_pred = _predict_recursive_at_origin(model, train_df, test_df, horizon, target_col)

            y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
            if len(y_pred) != horizon:
                raise ValueError(
                    f"Model '{model_name}' returned {len(y_pred)} predictions "
                    f"for horizon={horizon}; expected {horizon}"
                )

            # Create validation window
            val_window = ValidationWindow(
                window_id=window_id,
                train_start=train_df["date"].iloc[0],
                train_end=train_df["date"].iloc[-1],
                test_start=test_df["date"].iloc[0],
                test_end=test_df["date"].iloc[horizon - 1],
                horizon=horizon,
                y_true=y_true,
                y_pred=y_pred,
            )
            validation_windows.append(val_window)

        # Calculate metrics for each window
        window_metrics = []
        for w in validation_windows:
            # Need training target for MASE - use the training data for this window
            train_df = df.iloc[windows[w.window_id][0] : windows[w.window_id][1]]
            metrics = calculate_metrics(w.y_true, w.y_pred, train_df[target_col].values)
            window_metrics.append(metrics)

        # Aggregate
        agg_metrics = aggregate_metrics(window_metrics)

        horizon_results[horizon] = HorizonResults(
            horizon=horizon,
            windows=validation_windows,
            n_windows=len(validation_windows),
            metrics=agg_metrics,
        )

    # Overall metrics (average across horizons)
    all_metrics = []
    for hr in horizon_results.values():
        all_metrics.append(hr.metrics)
    overall = aggregate_metrics(all_metrics)

    return ModelValidationResults(
        model_name=model_name,
        horizon_results=horizon_results,
        overall_metrics=overall,
    )


def evaluate_on_final_test(
    df_dev: pd.DataFrame,
    df_test: pd.DataFrame,
    model_factory: Callable,
    model_name: str,
    horizons: list[int] | None = None,
    target_col: str = "total_revenue",
) -> dict[int, FinalTestHorizonResults]:
    """
    Evaluate a fixed model on a variable-length independent final test set.

    The model is fitted once on all development data and is never refitted on
    final-test observations. For horizon=1, every test observation is evaluated
    sequentially. For longer horizons, complete non-overlapping blocks are
    evaluated; actuals from completed blocks become available as history at the
    next origin. Any trailing incomplete block is excluded and reported.

    Args:
        df_dev: Development data used for the single model fit.
        df_test: Chronologically subsequent final-test observations.
        model_factory: Callable that returns a fresh model instance.
        model_name: Name used in validation error messages.
        horizons: Positive forecast horizons to evaluate.
        target_col: Target variable name.

    Returns:
        Per-horizon metrics and explicit counts of used/unused test observations.

    Raises:
        ValueError: If either data frame or the evaluation parameters are invalid.
    """
    if df_dev.empty:
        raise ValueError("Development data must not be empty")
    if df_test.empty:
        raise ValueError("Final Test is empty; independent evaluation cannot be performed")

    for label, frame in (("Development", df_dev), ("Final Test", df_test)):
        missing = {"date", target_col}.difference(frame.columns)
        if missing:
            raise ValueError(f"{label} data is missing required columns: {sorted(missing)}")
        if frame["date"].isna().any() or not frame["date"].is_monotonic_increasing:
            raise ValueError(f"{label} dates must be non-null and sorted in ascending order")
        if frame["date"].duplicated().any():
            raise ValueError(f"{label} dates must be unique")
        values = pd.to_numeric(frame[target_col], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{label} target '{target_col}' must contain only finite values")

    if df_test["date"].iloc[0] <= df_dev["date"].iloc[-1]:
        raise ValueError("Final Test dates must begin after the Development period")
    if not callable(model_factory):
        raise ValueError("model_factory must be callable")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")

    if horizons is None:
        horizons = [1, 3, 12]
    if not horizons:
        raise ValueError("horizons must contain at least one positive integer")
    if any(isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in horizons):
        raise ValueError("every horizon must be a positive integer")
    if len(set(horizons)) != len(horizons):
        raise ValueError("horizons must not contain duplicates")

    # Fit exactly once. Final-test actuals are used only as later-origin history.
    model = model_factory()
    features_dev = prepare_features(df_dev, target_col)
    model.fit(features_dev.X, features_dev.y)

    results: dict[int, FinalTestHorizonResults] = {}
    n_test = len(df_test)

    for horizon in horizons:
        y_true_all: list[float] = []
        y_pred_all: list[float] = []

        if horizon == 1:
            n_windows = n_test
            n_used = n_test
            current_history = df_dev.copy()
            for index in range(n_test):
                test_row = df_test.iloc[[index]].copy()
                prediction = _predict_recursive_at_origin(
                    model, current_history, test_row, 1, target_col
                )
                if len(prediction) != 1:
                    raise ValueError(
                        f"Model '{model_name}' returned {len(prediction)} predictions "
                        "for horizon=1; expected 1"
                    )
                y_pred_all.append(float(prediction[0]))
                y_true_all.append(float(test_row[target_col].iloc[0]))

                new_row = test_row.copy()
                new_row["is_historical"] = 1
                current_history = pd.concat([current_history, new_row], ignore_index=True)
        else:
            n_windows = n_test // horizon
            n_used = n_windows * horizon
            for window_index in range(n_windows):
                start = window_index * horizon
                end = start + horizon
                previous_test = df_test.iloc[:start].copy()
                if not previous_test.empty:
                    previous_test["is_historical"] = 1
                    history_df = pd.concat([df_dev, previous_test], ignore_index=True)
                else:
                    history_df = df_dev.copy()

                future_window = df_test.iloc[start:end].copy()
                predictions = _predict_recursive_at_origin(
                    model, history_df, future_window, horizon, target_col
                )
                if len(predictions) != horizon:
                    raise ValueError(
                        f"Model '{model_name}' returned {len(predictions)} predictions "
                        f"for horizon={horizon}; expected {horizon}"
                    )
                y_pred_all.extend(float(value) for value in predictions)
                y_true_all.extend(
                    float(value) for value in future_window[target_col].to_numpy(dtype=float)
                )

        metrics = calculate_metrics(
            np.asarray(y_true_all, dtype=float),
            np.asarray(y_pred_all, dtype=float),
            df_dev[target_col].to_numpy(dtype=float),
        )
        results[horizon] = FinalTestHorizonResults(
            horizon=horizon,
            metrics=metrics,
            n_windows=n_windows,
            n_observations_used=n_used,
            n_observations_unused=n_test - n_used,
        )

    return results
