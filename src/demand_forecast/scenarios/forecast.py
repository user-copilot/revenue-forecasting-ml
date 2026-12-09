"""
Recursive scenario forecasting for Phase 5.3.

Builds one recursive model-reference path and applies independent
monthly Phase 5.2 adjustments for each business scenario.
"""

from dataclasses import dataclass

import pandas as pd

from demand_forecast.config import config
from demand_forecast.data.features import prepare_features
from demand_forecast.scenarios.adjustments import calculate_total_adjustment
from demand_forecast.scenarios.config import ScenarioConfig


@dataclass(frozen=True)
class MonthlyAdjustmentDetail:
    """Month-by-month adjustment decomposition for one scenario."""

    month: str  # "YYYY-MM"
    quarter: int
    model_prediction: float
    total_adjustment: float
    final_adjustment: float
    cap_applied: bool
    # Full breakdown from Phase 5.2
    demand_marketing_effect: float
    demand_marketing_components: dict
    promo_effect: float
    promo_components: dict
    macro_impact: dict
    adjusted_revenue: float

    @property
    def gb_prediction(self) -> float:
        """Backward-compatible alias; the baseline may be any selected model."""
        return self.model_prediction


@dataclass(frozen=True)
class ScenarioForecastResult:
    """Complete forecast result for one scenario."""

    scenario_name: str
    monthly_forecast: pd.DataFrame  # columns: date, forecast
    quarterly_forecast: pd.DataFrame
    annual_forecast: pd.DataFrame
    monthly_adjustments: tuple[MonthlyAdjustmentDetail, ...]


@dataclass(frozen=True)
class ScenarioForecastCollection:
    """Selected-model reference forecast plus three scenario forecasts."""

    model_reference: ScenarioForecastResult
    optimistic: ScenarioForecastResult
    base: ScenarioForecastResult
    pessimistic: ScenarioForecastResult
    model_name: str

    @property
    def gb_reference(self) -> ScenarioForecastResult:
        """Backward-compatible alias for notebooks/tests written for GB-only Phase 5."""
        return self.model_reference


def _aggregate_quarterly(monthly_forecast: pd.DataFrame) -> pd.DataFrame:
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
    quarterly["period_status"] = quarterly["is_complete_period"].map(
        {True: "complete", False: "partial"}
    )
    return quarterly[
        ["quarter", "quarterly_forecast", "months_in_period", "is_complete_period", "period_status"]
    ]


def _aggregate_annual(monthly_forecast: pd.DataFrame) -> pd.DataFrame:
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
    annual["period_status"] = annual["is_complete_period"].map({True: "complete", False: "partial"})
    return annual[
        ["year", "annual_forecast", "months_in_period", "is_complete_period", "period_status"]
    ]


def _run_recursive_forecast(
    historical_df: pd.DataFrame,
    future_df: pd.DataFrame,
    model,
    feature_names: list[str],
    horizon: int = 14,
    target_col: str = "total_revenue",
) -> list[float]:
    """
    Build the unadjusted recursive model-reference path.

    Previous model predictions are appended to history for lag/rolling features.
    Scenario adjustments are intentionally applied only after this path is built.

    Args:
        historical_df: Observed historical data
        future_df: Future rows with deterministic driver components
        model: Fitted model
        feature_names: Feature names from training
        horizon: Forecast horizon
        target_col: Target column name

    Returns:
        Unadjusted recursive model predictions.
    """
    history = historical_df.copy()
    predictions: list[float] = []
    max_lag = max(config.features.lags) if config.features.lags else 12

    for i in range(horizon):
        future_row = future_df.iloc[i : i + 1]
        hist_tail = history.tail(max_lag)
        combined = pd.concat([hist_tail, future_row], ignore_index=True)
        step_features = prepare_features(combined, target_col)
        X_next = step_features.X.iloc[-1:].reindex(columns=feature_names, fill_value=0)

        predict_recursive = getattr(model, "predict_recursive", None)
        if callable(predict_recursive):
            prediction_values = predict_recursive(
                1,
                history,
                target_col=target_col,
                future_df=future_row,
            )
            if len(prediction_values) != 1:
                raise ValueError(
                    "Model predict_recursive must return exactly one prediction per step"
                )
            model_prediction = float(prediction_values[0])
        else:
            model_prediction = float(model.predict(X_next)[0])

        new_row = future_row.copy()
        new_row[target_col] = model_prediction
        new_row["is_historical"] = 1
        new_row["is_forecast"] = 0
        history = pd.concat([history, new_row], ignore_index=True)
        predictions.append(model_prediction)

    return predictions


def _build_scenario_forecast_from_reference(
    scenario: ScenarioConfig,
    original_future_df: pd.DataFrame,
    model_reference: ScenarioForecastResult,
    horizon: int,
) -> ScenarioForecastResult:
    """Apply independent monthly scenario adjustments to one model-reference path."""
    reference_predictions = model_reference.monthly_forecast["forecast"].iloc[:horizon]
    forecast_dates = model_reference.monthly_forecast["date"].iloc[:horizon]
    adjustments: list[MonthlyAdjustmentDetail] = []
    adjusted_predictions: list[float] = []

    for step, model_prediction in enumerate(reference_predictions):
        current_date = pd.Timestamp(forecast_dates.iloc[step])
        month_str = current_date.strftime("%Y-%m")
        quarter = (current_date.month - 1) // 3 + 1
        year = current_date.year
        baseline_budget = original_future_df.iloc[step]["marketing_budget"]

        adj_result = calculate_total_adjustment(
            scenario_config=scenario,
            year=year,
            quarter=quarter,
            month=month_str,
            baseline_budget=baseline_budget,
        )
        adjusted_revenue = float(model_prediction) * (1.0 + adj_result.final_adjustment)
        adjusted_predictions.append(adjusted_revenue)

        adjustments.append(
            MonthlyAdjustmentDetail(
                month=month_str,
                quarter=quarter,
                model_prediction=float(model_prediction),
                total_adjustment=adj_result.total_adjustment,
                final_adjustment=adj_result.final_adjustment,
                cap_applied=adj_result.cap_applied,
                demand_marketing_effect=adj_result.demand_marketing.total_effect,
                demand_marketing_components={
                    "demand_contribution": adj_result.demand_marketing.demand_contribution,
                    "marketing_contribution": adj_result.demand_marketing.marketing_contribution,
                    "interaction_contribution": adj_result.demand_marketing.interaction_contribution,
                },
                promo_effect=adj_result.promo.promo_effect,
                promo_components={
                    "budget_contribution": adj_result.promo.budget_contribution,
                    "intensity_contribution": adj_result.promo.intensity_contribution,
                },
                macro_impact={
                    "year": adj_result.macro_impact.year,
                    "raw_market_demand": adj_result.macro_impact.raw_market_demand,
                    "raw_marketing_effectiveness": adj_result.macro_impact.raw_marketing_effectiveness,
                    "effective_market_demand": adj_result.macro_impact.effective_market_demand,
                    "effective_marketing_effectiveness": adj_result.macro_impact.effective_marketing_effectiveness,
                    "market_demand_override_applied": adj_result.macro_impact.market_demand_override_applied,
                    "marketing_effectiveness_override_applied": adj_result.macro_impact.marketing_effectiveness_override_applied,
                },
                adjusted_revenue=adjusted_revenue,
            )
        )

    monthly_df = pd.DataFrame(
        {
            "date": forecast_dates.to_numpy(),
            "forecast": adjusted_predictions,
        }
    )
    return ScenarioForecastResult(
        scenario_name=scenario.name,
        monthly_forecast=monthly_df,
        quarterly_forecast=_aggregate_quarterly(monthly_df),
        annual_forecast=_aggregate_annual(monthly_df),
        monthly_adjustments=tuple(adjustments),
    )


def run_scenario_forecast(
    scenario: ScenarioConfig,
    historical_df: pd.DataFrame,
    original_future_df: pd.DataFrame,
    model,
    feature_names: list[str],
    horizon: int = 14,
    target_col: str = "total_revenue",
) -> ScenarioForecastResult:
    """Generate one scenario by adjusting its unmodified model-reference path."""
    model_reference = _run_model_reference_forecast(
        historical_df=historical_df,
        original_future_df=original_future_df,
        model=model,
        feature_names=feature_names,
        horizon=horizon,
        target_col=target_col,
    )
    return _build_scenario_forecast_from_reference(
        scenario=scenario,
        original_future_df=original_future_df,
        model_reference=model_reference,
        horizon=horizon,
    )


def _run_model_reference_forecast(
    historical_df: pd.DataFrame,
    original_future_df: pd.DataFrame,
    model,
    feature_names: list[str],
    horizon: int = 14,
    target_col: str = "total_revenue",
) -> ScenarioForecastResult:
    """
    Run the selected-model reference forecast without scenario adjustments.

    Builds the single unadjusted recursive path shared by all scenarios.
    This ensures Base scenario equivalence for any supported model.
    """
    predictions = _run_recursive_forecast(
        historical_df=historical_df,
        future_df=original_future_df,
        model=model,
        feature_names=feature_names,
        horizon=horizon,
        target_col=target_col,
    )

    forecast_dates = original_future_df["date"].iloc[:horizon].values
    monthly_df = pd.DataFrame(
        {
            "date": forecast_dates,
            "forecast": predictions,
        }
    )

    quarterly_df = _aggregate_quarterly(monthly_df)
    annual_df = _aggregate_annual(monthly_df)

    return ScenarioForecastResult(
        scenario_name="model_reference",
        monthly_forecast=monthly_df,
        quarterly_forecast=quarterly_df,
        annual_forecast=annual_df,
        monthly_adjustments=(),
    )


def run_all_scenario_forecasts(
    historical_df: pd.DataFrame,
    original_future_df: pd.DataFrame,
    model,
    feature_names: list[str],
    scenarios: dict[str, ScenarioConfig] | None = None,
    horizon: int = 14,
    model_name: str = "selected_model",
) -> ScenarioForecastCollection:
    """
    Generate the selected-model reference plus Optimistic, Base and Pessimistic forecasts.

    The reference uses the same recursive engine without adjustments.
    Each scenario applies Phase 5.2 adjustments to the unadjusted recursive
    model path; scenario adjustments do not alter subsequent model predictions.

    Args:
        historical_df: 94 months of observed historical data
        original_future_df: 14 months of original future data (is_forecast==1)
        model: Fitted forecaster (already trained); supports recursive prediction when available
        feature_names: Feature names from training (used by the generic predict fallback)
        scenarios: Optional dict of scenario configs (defaults to standard templates)
        horizon: Number of forecast months
        model_name: Human-readable selected model name for result metadata

    Returns:
        ScenarioForecastCollection with the model reference and three scenarios.
    """
    from demand_forecast.scenarios.config import (
        create_base_scenario,
        create_optimistic_scenario,
        create_pessimistic_scenario,
    )

    if scenarios is None:
        scenarios = {
            "optimistic": create_optimistic_scenario(),
            "base": create_base_scenario(),
            "pessimistic": create_pessimistic_scenario(),
        }

    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, int)
        or not 1 <= horizon <= len(original_future_df)
    ):
        raise ValueError(
            "horizon must be a positive integer no greater than the available future rows"
        )

    # 1. Selected-model reference forecast (recursive, no scenario adjustments)
    model_ref_result = _run_model_reference_forecast(
        historical_df=historical_df,
        original_future_df=original_future_df,
        model=model,
        feature_names=feature_names,
        horizon=horizon,
    )

    # 2. Apply each scenario's monthly adjustments to that same reference path
    scenario_results = {
        name: _build_scenario_forecast_from_reference(
            scenario=scenario,
            original_future_df=original_future_df,
            model_reference=model_ref_result,
            horizon=horizon,
        )
        for name, scenario in scenarios.items()
    }

    return ScenarioForecastCollection(
        model_reference=model_ref_result,
        optimistic=scenario_results["optimistic"],
        base=scenario_results["base"],
        pessimistic=scenario_results["pessimistic"],
        model_name=model_name,
    )
