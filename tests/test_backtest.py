"""Tests for adaptive walk-forward validation and metric edge cases."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from demand_forecast.validation import backtest


class StubModel:
    """Minimal estimator used to test validation window orchestration."""

    def fit(self, X, y):
        self.n_train = len(y)
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=float)


@pytest.fixture
def validation_df():
    """Create a deterministic monthly development dataset."""
    return pd.DataFrame(
        {
            "date": pd.date_range("2019-01-01", periods=94, freq="MS"),
            "total_revenue": np.arange(1, 95, dtype=float),
        }
    )


@pytest.mark.parametrize(
    ("n_total", "expected"),
    [
        (60, {1: 12, 3: 4, 12: 1}),
        (82, {1: 34, 3: 11, 12: 2}),
        (94, {1: 46, 3: 15, 12: 3}),
    ],
)
def test_expanding_windows_use_actual_development_length(n_total, expected):
    for horizon, expected_count in expected.items():
        windows = backtest.expanding_window_indices(
            n_total=n_total,
            initial_train=48,
            horizon=horizon,
            step=horizon,
        )

        assert len(windows) == expected_count
        assert all(test_end - test_start == horizon for _, _, test_start, test_end in windows)
        assert all(train_end == test_start for _, train_end, test_start, _ in windows)
        assert all(
            next_train_end - train_end == horizon
            for (_, train_end, _, _), (_, next_train_end, _, _) in zip(
                windows, windows[1:], strict=False
            )
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_total": 0, "initial_train": 1, "horizon": 1, "step": 1}, "n_total"),
        ({"n_total": 10, "initial_train": 0, "horizon": 1, "step": 1}, "initial_train"),
        ({"n_total": 10, "initial_train": 1, "horizon": 0, "step": 1}, "horizon"),
        ({"n_total": 10, "initial_train": 1, "horizon": 1, "step": 0}, "step"),
        ({"n_total": 10, "initial_train": 1, "horizon": 1, "step": 1, "gap": -1}, "gap"),
    ],
)
def test_expanding_windows_reject_invalid_parameters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        backtest.expanding_window_indices(**kwargs)


def test_expanding_windows_include_previous_test_block_after_gap():
    windows = backtest.expanding_window_indices(
        n_total=12,
        initial_train=5,
        horizon=2,
        step=2,
        gap=1,
    )

    assert windows == [(0, 5, 6, 8), (0, 8, 9, 11)]


def test_run_walkforward_uses_dataframe_length_and_step_equals_horizon(validation_df, monkeypatch):
    fitted_lengths = []

    def fake_prepare_features(df, target_col):
        return SimpleNamespace(
            X=pd.DataFrame({"feature": np.arange(len(df), dtype=float)}),
            y=df[target_col].to_numpy(dtype=float),
        )

    def model_factory():
        model = StubModel()
        original_fit = model.fit

        def record_fit(X, y):
            fitted_lengths.append(len(y))
            return original_fit(X, y)

        model.fit = record_fit
        return model

    monkeypatch.setattr(backtest, "prepare_features", fake_prepare_features)
    monkeypatch.setattr(backtest, "_get_max_history_needed", lambda: 0)
    monkeypatch.setattr(
        backtest,
        "_predict_recursive_at_origin",
        lambda model, history, future, horizon, target_col: np.zeros(horizon),
    )

    for n_total, expected in (
        (60, {1: 12, 3: 4, 12: 1}),
        (82, {1: 34, 3: 11, 12: 2}),
        (94, {1: 46, 3: 15, 12: 3}),
    ):
        result = backtest.run_walkforward_validation(
            validation_df.iloc[:n_total].copy(),
            model_factory,
            "stub",
            horizons=[1, 3, 12],
            initial_train=48,
        )
        assert {
            horizon: horizon_result.n_windows
            for horizon, horizon_result in result.horizon_results.items()
        } == expected

    assert fitted_lengths
    assert min(fitted_lengths) == 48


def test_run_walkforward_rejects_insufficient_history(validation_df, monkeypatch):
    with pytest.raises(ValueError, match="at least 60 are required"):
        backtest.run_walkforward_validation(
            validation_df.iloc[:59].copy(),
            StubModel,
            "stub",
            horizons=[12],
            initial_train=48,
        )


def test_run_walkforward_rejects_unsorted_dates(validation_df):
    unsorted = validation_df.iloc[::-1].copy()
    with pytest.raises(ValueError, match="sorted in ascending order"):
        backtest.run_walkforward_validation(
            unsorted, StubModel, "stub", horizons=[1], initial_train=48
        )


def test_calculate_metrics_excludes_nan_and_infinite_pairs():
    metrics = backtest.calculate_metrics(
        np.array([10.0, np.nan, 30.0, np.inf]),
        np.array([12.0, 20.0, 33.0, 5.0]),
        np.array([5.0, 7.0, 9.0]),
    )

    assert metrics["mae"] == pytest.approx(2.5)
    assert metrics["rmse"] == pytest.approx(np.sqrt(6.5))
    assert metrics["wape"] == pytest.approx(5.0 / 40.0)


def test_calculate_metrics_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="same shape"):
        backtest.calculate_metrics(np.array([1.0, 2.0]), np.array([1.0]))


def test_aggregate_metrics_ignores_non_finite_values():
    result = backtest.aggregate_metrics(
        [
            {"mae": 2.0, "rmse": 3.0, "wape": np.inf, "mase": np.nan},
            {"mae": np.nan, "rmse": 5.0, "wape": 0.5, "mase": 1.0},
        ]
    )

    assert result["mae"] == pytest.approx(2.0)
    assert result["rmse"] == pytest.approx(4.0)
    assert result["wape"] == pytest.approx(0.5)
    assert result["mase"] == pytest.approx(1.0)


def test_final_test_uses_all_complete_blocks_and_reports_remainders(validation_df, monkeypatch):
    df_dev = validation_df.iloc[:60].copy()
    df_test = validation_df.iloc[60:].copy()
    model = StubModel()
    fit_calls = []
    recursive_origins = []

    original_fit = model.fit

    def record_fit(X, y):
        fit_calls.append(len(y))
        return original_fit(X, y)

    model.fit = record_fit

    def fake_prepare_features(df, target_col):
        return SimpleNamespace(
            X=pd.DataFrame({"feature": np.arange(len(df), dtype=float)}),
            y=df[target_col].to_numpy(dtype=float),
        )

    def fake_prepare_future_features(history, future, target_col):
        return pd.DataFrame({"feature": [0.0]}), future["date"]

    def fake_recursive(model_arg, history, future, horizon, target_col):
        recursive_origins.append((horizon, len(history), float(history[target_col].iloc[-1])))
        return np.zeros(horizon, dtype=float)

    monkeypatch.setattr(backtest, "prepare_features", fake_prepare_features)
    monkeypatch.setattr(backtest, "prepare_future_features", fake_prepare_future_features)
    monkeypatch.setattr(backtest, "_predict_recursive_at_origin", fake_recursive)

    results = backtest.evaluate_on_final_test(
        df_dev,
        df_test,
        lambda: model,
        "stub",
        horizons=[1, 3, 12],
    )

    assert results[1].n_windows == 34
    assert results[1].n_observations_used == 34
    assert results[1].n_observations_unused == 0

    assert results[3].n_windows == 11
    assert results[3].n_observations_used == 33
    assert results[3].n_observations_unused == 1

    assert results[12].n_windows == 2
    assert results[12].n_observations_used == 24
    assert results[12].n_observations_unused == 10

    assert fit_calls == [60]
    assert (1, 61, 61.0) in recursive_origins
    assert (3, 63, 63.0) in recursive_origins
    assert (12, 72, 72.0) in recursive_origins


def test_final_test_shorter_than_horizon_reports_all_observations_unused(
    validation_df, monkeypatch
):
    df_dev = validation_df.iloc[:60].copy()
    df_test = validation_df.iloc[60:71].copy()

    def fake_prepare_features(df, target_col):
        return SimpleNamespace(
            X=pd.DataFrame({"feature": np.arange(len(df), dtype=float)}),
            y=df[target_col].to_numpy(dtype=float),
        )

    monkeypatch.setattr(backtest, "prepare_features", fake_prepare_features)

    result = backtest.evaluate_on_final_test(
        df_dev,
        df_test,
        StubModel,
        "stub",
        horizons=[12],
    )[12]

    assert result.n_windows == 0
    assert result.n_observations_used == 0
    assert result.n_observations_unused == 11
    assert np.isnan(result.metrics["mae"])


def test_final_test_rejects_empty_test_period(validation_df):
    with pytest.raises(ValueError, match="Final Test is empty"):
        backtest.evaluate_on_final_test(
            validation_df.iloc[:94].copy(),
            validation_df.iloc[:0].copy(),
            StubModel,
            "stub",
        )


def test_final_test_12_months_produces_complete_windows(validation_df, monkeypatch):
    df_dev = validation_df.iloc[:82].copy()
    df_test = validation_df.iloc[82:94].copy()

    def fake_prepare_features(df, target_col):
        return SimpleNamespace(
            X=pd.DataFrame({"feature": np.arange(len(df), dtype=float)}),
            y=df[target_col].to_numpy(dtype=float),
        )

    monkeypatch.setattr(backtest, "prepare_features", fake_prepare_features)
    monkeypatch.setattr(
        backtest,
        "_predict_recursive_at_origin",
        lambda model, history, future, horizon, target_col: np.zeros(horizon),
    )

    results = backtest.evaluate_on_final_test(
        df_dev, df_test, StubModel, "stub", horizons=[1, 3, 12]
    )

    assert (
        results[1].n_windows,
        results[1].n_observations_used,
        results[1].n_observations_unused,
    ) == (12, 12, 0)
    assert (
        results[3].n_windows,
        results[3].n_observations_used,
        results[3].n_observations_unused,
    ) == (4, 12, 0)
    assert (
        results[12].n_windows,
        results[12].n_observations_used,
        results[12].n_observations_unused,
    ) == (1, 12, 0)


def test_calculate_metrics_uses_seasonal_lag_for_mase():
    y_train = np.array(
        [
            100.0,
            110.0,
            120.0,
            130.0,
            140.0,
            150.0,
            160.0,
            170.0,
            180.0,
            190.0,
            200.0,
            210.0,
            112.0,
            122.0,
            132.0,
            142.0,
            152.0,
            162.0,
            172.0,
            182.0,
            192.0,
            202.0,
            212.0,
            222.0,
        ]
    )
    result = backtest.calculate_metrics(
        np.array([10.0, 20.0]),
        np.array([12.0, 23.0]),
        y_train,
    )

    seasonal_scale = np.mean(np.abs(y_train[12:] - y_train[:-12]))
    assert result["mae"] == pytest.approx(2.5)
    assert result["mase"] == pytest.approx(2.5 / seasonal_scale)


def test_calculate_metrics_returns_nan_mase_when_history_shorter_than_seasonality():
    result = backtest.calculate_metrics(
        np.array([10.0]), np.array([12.0]), np.arange(12, dtype=float)
    )
    assert np.isnan(result["mase"])


@pytest.mark.parametrize("seasonality", [0, -1, True, 1.5])
def test_calculate_metrics_rejects_invalid_seasonality(seasonality):
    with pytest.raises(ValueError, match="seasonality"):
        backtest.calculate_metrics(
            np.array([1.0]), np.array([2.0]), np.arange(24, dtype=float), seasonality
        )
