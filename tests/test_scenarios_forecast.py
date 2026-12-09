"""
Tests for Phase 5.3 recursive scenario forecasting.

Verifies:
- Shared unadjusted recursive model-reference path across scenarios
- Independent monthly scenario adjustments
- Correct month-by-month adjustment application
- Base scenario equivalence to the selected-model reference
- Scenario independence
- Correct forecast horizon and dates
- Preservation of the selected-model reference
- Full adjustment decomposition
- Error handling and integration with Phase 5.2
"""

import numpy as np
import pandas as pd
import pytest

from demand_forecast.config import config
from demand_forecast.data.features import prepare_features
from demand_forecast.data.generate import generate_clean_data
from demand_forecast.models.baselines import NaiveForecaster, SeasonalNaiveForecaster
from demand_forecast.models.gb import GBForecaster
from demand_forecast.models.ridge import RidgeForecaster
from demand_forecast.scenarios.config import (
    create_base_scenario,
    create_optimistic_scenario,
    create_pessimistic_scenario,
)
from demand_forecast.scenarios.forecast import (
    MonthlyAdjustmentDetail,
    ScenarioForecastCollection,
    ScenarioForecastResult,
    run_all_scenario_forecasts,
    run_scenario_forecast,
)


@pytest.fixture(scope="module")
def trained_model_and_data():
    """Train GB model on historical data and return model, feature_names, and data splits."""
    # Generate clean data
    df_clean, _ = generate_clean_data(config.data)

    # Split historical (94 months) and future (14 months)
    historical_df = df_clean[df_clean["is_historical"] == 1].copy()
    future_df = df_clean[df_clean["is_forecast"] == 1].copy()

    assert len(historical_df) == 94
    assert len(future_df) == 14

    # Train GB model on historical data
    model = GBForecaster(params=config.models.gb_params.copy())
    features = prepare_features(historical_df, "total_revenue")
    model.fit(features.X, features.y)

    return model, features.feature_names, historical_df, future_df


class TestScenarioOutputIndependence:
    """Tests that scenario outputs remain distinct and do not interfere."""

    def test_scenarios_have_independent_outputs(self, trained_model_and_data):
        """Each scenario produces its own adjusted forecast result."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        scenarios = {
            "optimistic": create_optimistic_scenario(),
            "base": create_base_scenario(),
            "pessimistic": create_pessimistic_scenario(),
        }

        # Run all forecasts
        collection = run_all_scenario_forecasts(
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
            scenarios=scenarios,
        )

        # Verify each scenario has its own forecast
        assert isinstance(collection.optimistic, ScenarioForecastResult)
        assert isinstance(collection.base, ScenarioForecastResult)
        assert isinstance(collection.pessimistic, ScenarioForecastResult)

        # Verify they have different predictions
        opt_preds = collection.optimistic.monthly_forecast["forecast"].values
        base_preds = collection.base.monthly_forecast["forecast"].values
        pess_preds = collection.pessimistic.monthly_forecast["forecast"].values

        # At least some predictions should differ
        assert not np.allclose(opt_preds, base_preds)
        assert not np.allclose(base_preds, pess_preds)
        assert not np.allclose(opt_preds, pess_preds)

    def test_base_scenario_output_is_valid(self, trained_model_and_data):
        """Base scenario returns valid monthly outputs and adjustment details."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        base_scenario = create_base_scenario()

        result = run_scenario_forecast(
            scenario=base_scenario,
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        # Verify 14 months of predictions
        assert len(result.monthly_forecast) == 14
        assert len(result.monthly_adjustments) == 14

        # Each month should have a valid adjusted_revenue
        for adj in result.monthly_adjustments:
            assert np.isfinite(adj.adjusted_revenue)
            assert adj.adjusted_revenue > 0

    def test_scenario_outputs_do_not_interfere(self, trained_model_and_data):
        """Running one scenario does not change the outputs of another."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        # Run scenarios individually
        opt_result = run_scenario_forecast(
            scenario=create_optimistic_scenario(),
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )
        base_result = run_scenario_forecast(
            scenario=create_base_scenario(),
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )
        pess_result = run_scenario_forecast(
            scenario=create_pessimistic_scenario(),
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        # All should have 14 months
        assert len(opt_result.monthly_forecast) == 14
        assert len(base_result.monthly_forecast) == 14
        assert len(pess_result.monthly_forecast) == 14

        # Predictions should differ (scenarios have different configs)
        opt_preds = opt_result.monthly_forecast["forecast"].values
        base_preds = base_result.monthly_forecast["forecast"].values
        pess_preds = pess_result.monthly_forecast["forecast"].values

        # Optimistic should generally be higher than base
        # (not strictly guaranteed for all months due to cap, but on average)
        assert opt_preds.mean() > base_preds.mean()
        # Pessimistic should generally be lower than base
        assert pess_preds.mean() < base_preds.mean()


class TestMonthByMonthAdjustmentApplication:
    """Tests that adjustments are applied correctly at each month."""

    def test_adjustment_called_with_correct_quarter_and_month(self, trained_model_and_data):
        """calculate_total_adjustment receives correct quarter and YYYY-MM."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        base_scenario = create_base_scenario()
        result = run_scenario_forecast(
            scenario=base_scenario,
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        # Check each month's adjustment has correct quarter and month string
        expected_months = [
            ("2026-11", 4),
            ("2026-12", 4),
            ("2027-01", 1),
            ("2027-02", 1),
            ("2027-03", 1),
            ("2027-04", 2),
            ("2027-05", 2),
            ("2027-06", 2),
            ("2027-07", 3),
            ("2027-08", 3),
            ("2027-09", 3),
            ("2027-10", 4),
            ("2027-11", 4),
            ("2027-12", 4),
        ]

        for i, (exp_month, exp_quarter) in enumerate(expected_months):
            adj = result.monthly_adjustments[i]
            assert adj.month == exp_month
            assert adj.quarter == exp_quarter

    def test_final_adjustment_capped_at_pm_20_percent(self, trained_model_and_data):
        """Final adjustment is capped at ±20%."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        base_scenario = create_base_scenario()
        result = run_scenario_forecast(
            scenario=base_scenario,
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        for adj in result.monthly_adjustments:
            assert -0.20 <= adj.final_adjustment <= 0.20
            # If cap was applied, total_adjustment should exceed bounds
            if adj.cap_applied:
                assert abs(adj.total_adjustment) > 0.20
            else:
                assert abs(adj.total_adjustment) <= 0.20

    def test_adjusted_revenue_formula(self, trained_model_and_data):
        """Adjusted revenue = model_prediction * (1 + final_adjustment)."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        base_scenario = create_base_scenario()
        result = run_scenario_forecast(
            scenario=base_scenario,
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        for adj in result.monthly_adjustments:
            expected = adj.model_prediction * (1.0 + adj.final_adjustment)
            assert np.isclose(adj.adjusted_revenue, expected, rtol=1e-10)

    def test_adjustment_decomposition_preserved(self, trained_model_and_data):
        """Full Phase 5.2 decomposition is stored for each month."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        base_scenario = create_base_scenario()
        result = run_scenario_forecast(
            scenario=base_scenario,
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        for adj in result.monthly_adjustments:
            # Demand & Marketing components
            assert "demand_contribution" in adj.demand_marketing_components
            assert "marketing_contribution" in adj.demand_marketing_components
            assert "interaction_contribution" in adj.demand_marketing_components

            # Sum should equal total effect
            dm_sum = (
                adj.demand_marketing_components["demand_contribution"]
                + adj.demand_marketing_components["marketing_contribution"]
                + adj.demand_marketing_components["interaction_contribution"]
            )
            assert np.isclose(dm_sum, adj.demand_marketing_effect, rtol=1e-10)

            # Promo components
            assert "budget_contribution" in adj.promo_components
            assert "intensity_contribution" in adj.promo_components

            promo_sum = (
                adj.promo_components["budget_contribution"]
                + adj.promo_components["intensity_contribution"]
            )
            assert np.isclose(promo_sum, adj.promo_effect, rtol=1e-10)

            # Macro impact
            assert "effective_market_demand" in adj.macro_impact
            assert "effective_marketing_effectiveness" in adj.macro_impact
            assert "market_demand_override_applied" in adj.macro_impact
            assert "marketing_effectiveness_override_applied" in adj.macro_impact


class TestBaseEquivalenceToModelReference:
    """Tests that Base scenario reproduces original model reference."""

    def test_base_equals_model_reference(self, trained_model_and_data):
        """Base scenario with zero deviations matches model reference within 1e-10."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        # Run all forecasts
        collection = run_all_scenario_forecasts(
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        reference_preds = collection.model_reference.monthly_forecast["forecast"].values
        base_preds = collection.base.monthly_forecast["forecast"].values

        # Should match within numerical precision
        max_diff = np.max(np.abs(reference_preds - base_preds))
        assert max_diff < 1e-10, f"Max difference: {max_diff}"

    def test_base_scenario_config_has_zero_deviations(self):
        """Base scenario template has correct zero-deviation config."""
        base = create_base_scenario()

        assert base.promo.budget_deviation == 0.0
        assert base.promo.intensity == 0
        assert base.marketing_effectiveness_override == 0.0
        assert base.market_demand_override is None
        # Macro config is empty (all zeros)


class TestScenarioIndependence:
    """Tests that scenarios produce independent forecasts."""

    def test_optimistic_base_pessimistic_differ(self, trained_model_and_data):
        """Three scenarios produce meaningfully different forecasts."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        collection = run_all_scenario_forecasts(
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        opt = collection.optimistic.monthly_forecast["forecast"].values
        base = collection.base.monthly_forecast["forecast"].values
        pess = collection.pessimistic.monthly_forecast["forecast"].values

        # Optimistic > Base > Pessimistic on average
        assert opt.mean() > base.mean()
        assert base.mean() > pess.mean()

    def test_different_promo_configs_produce_different_results(self, trained_model_and_data):
        """Different promo budget deviations lead to different forecasts."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        # Custom scenarios with only budget_deviation differing
        from demand_forecast.scenarios.config import PromoConfig, ScenarioConfig

        scen_plus = ScenarioConfig(
            name="plus10",
            promo=PromoConfig(budget_deviation=0.10, intensity=0),
        )
        scen_minus = ScenarioConfig(
            name="minus10",
            promo=PromoConfig(budget_deviation=-0.10, intensity=0),
        )

        result_plus = run_scenario_forecast(
            scenario=scen_plus,
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )
        result_minus = run_scenario_forecast(
            scenario=scen_minus,
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        plus_preds = result_plus.monthly_forecast["forecast"].values
        minus_preds = result_minus.monthly_forecast["forecast"].values

        assert plus_preds.mean() > minus_preds.mean()


class TestForecastHorizonAndDates:
    """Tests that forecast horizon and dates are correct."""

    def test_14_month_horizon(self, trained_model_and_data):
        """Exactly 14 months forecasted."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        result = run_scenario_forecast(
            scenario=create_base_scenario(),
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        assert len(result.monthly_forecast) == 14
        assert len(result.monthly_adjustments) == 14

    def test_correct_monthly_dates(self, trained_model_and_data):
        """Monthly dates are Nov 2026 through Dec 2027."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        result = run_scenario_forecast(
            scenario=create_base_scenario(),
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        dates = result.monthly_forecast["date"].values
        assert dates[0] == np.datetime64("2026-11-01")
        assert dates[-1] == np.datetime64("2027-12-01")

        # All months consecutive - check using month difference
        for i in range(1, len(dates)):
            diff_months = (
                dates[i].astype("datetime64[M]") - dates[i - 1].astype("datetime64[M]")
            ).astype(int)
            assert diff_months == 1

    def test_correct_quarterly_aggregation(self, trained_model_and_data):
        """Quarterly aggregates have correct quarters."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        result = run_scenario_forecast(
            scenario=create_base_scenario(),
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        quarters = result.quarterly_forecast["quarter"].values
        expected = ["2026Q4", "2027Q1", "2027Q2", "2027Q3", "2027Q4"]
        assert list(quarters) == expected

    def test_correct_annual_aggregation(self, trained_model_and_data):
        """Annual aggregates have correct years."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        result = run_scenario_forecast(
            scenario=create_base_scenario(),
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        years = result.annual_forecast["year"].values
        assert list(years) == [2026, 2027]


class TestQ4YearQuarterIndependence:
    """Tests that Q4 2026 and Q4 2027 use independent macro scores."""

    def test_q4_2026_and_q4_2027_independent_scores(self, trained_model_and_data):
        """Q4 2026 and Q4 2027 use their own macro scores independently."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        from demand_forecast.scenarios.config import MacroConfig, ScenarioConfig

        # Set different scores for Q4 2026 vs Q4 2027
        # Q4 2026: military_situation = 5 (high positive impact)
        # Q4 2027: military_situation = -5 (high negative impact)
        macro = MacroConfig(
            quarterly_scores={
                (2026, 4): {
                    "military_situation": 5,
                    "tax_policy": 0,
                    "economic_recovery_funding": 0,
                },
                (2027, 4): {
                    "military_situation": -5,
                    "tax_policy": 0,
                    "economic_recovery_funding": 0,
                },
            }
        )
        scenario = ScenarioConfig(
            name="test_q4_independence",
            macro=macro,
            market_demand_override=None,  # Use macro-derived
            marketing_effectiveness_override=0.0,
        )

        result = run_scenario_forecast(
            scenario=scenario,
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        # Filter by quarter field and year prefix
        q4_2026_adjs = [
            a for a in result.monthly_adjustments if a.quarter == 4 and a.month.startswith("2026")
        ]
        q4_2027_adjs = [
            a for a in result.monthly_adjustments if a.quarter == 4 and a.month.startswith("2027")
        ]

        assert len(q4_2026_adjs) > 0, "Should have Q4 2026 adjustments"
        assert len(q4_2027_adjs) > 0, "Should have Q4 2027 adjustments"

        # Q4 2026 should have positive market demand (score 5 * 0.8 = 4.0 pp = 0.04)
        # Q4 2027 should have negative market demand (score -5 * 0.8 = -4.0 pp = -0.04)
        for adj in q4_2026_adjs:
            assert adj.macro_impact["effective_market_demand"] > 0, (
                f"Q4 2026 should have positive market demand, got {adj.macro_impact['effective_market_demand']}"
            )
        for adj in q4_2027_adjs:
            assert adj.macro_impact["effective_market_demand"] < 0, (
                f"Q4 2027 should have negative market demand, got {adj.macro_impact['effective_market_demand']}"
            )

        # Verify the macro impact year field is correct
        for adj in q4_2026_adjs:
            assert adj.macro_impact["year"] == 2026
        for adj in q4_2027_adjs:
            assert adj.macro_impact["year"] == 2027

    def test_base_equals_model_reference_preserved(self, trained_model_and_data):
        """Base scenario still matches model reference within 1e-10 (regression guard)."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        collection = run_all_scenario_forecasts(
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        reference_preds = collection.model_reference.monthly_forecast["forecast"].values
        base_preds = collection.base.monthly_forecast["forecast"].values

        max_diff = np.max(np.abs(reference_preds - base_preds))
        assert max_diff < 1e-10, f"Base/model-reference equivalence broken: max diff = {max_diff}"


class TestModelReferencePreservation:
    """Tests that original model reference is preserved and independent."""

    def test_model_reference_unchanged_by_scenarios(self, trained_model_and_data):
        """Running scenarios doesn't modify model reference."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        # Get model reference by running collection
        collection = run_all_scenario_forecasts(
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        reference_preds = collection.model_reference.monthly_forecast["forecast"].values

        # Run again - should get identical results
        collection2 = run_all_scenario_forecasts(
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        reference_preds2 = collection2.gb_reference.monthly_forecast["forecast"].values

        assert np.allclose(reference_preds, reference_preds2)

    def test_model_reference_has_no_adjustments(self, trained_model_and_data):
        """model reference has empty adjustments tuple."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        collection = run_all_scenario_forecasts(
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        assert len(collection.model_reference.monthly_adjustments) == 0
        assert collection.model_reference.scenario_name == "model_reference"

    def test_model_reference_is_properly_constructed(self, trained_model_and_data):
        """model reference forecast has correct structure and values."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        collection = run_all_scenario_forecasts(
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        # model reference should have 14 months of predictions
        assert len(collection.model_reference.monthly_forecast) == 14
        assert len(collection.model_reference.monthly_adjustments) == 0
        assert collection.model_reference.scenario_name == "model_reference"

        # All predictions should be finite and positive
        preds = collection.model_reference.monthly_forecast["forecast"].values
        assert all(np.isfinite(preds))
        assert all(preds > 0)


class TestMinus100PercentBudget:
    """Tests the -100% budget deviation edge case."""

    def test_minus_100_percent_budget_allowed(self, trained_model_and_data):
        """Scenario with budget_deviation=-1.0 runs without error."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        from demand_forecast.scenarios.config import PromoConfig, ScenarioConfig

        scen = ScenarioConfig(
            name="zero_budget",
            promo=PromoConfig(budget_deviation=-1.0, intensity=0),
        )

        result = run_scenario_forecast(
            scenario=scen,
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        assert len(result.monthly_forecast) == 14
        # Budget contribution should be -promo_sensitivity (since budget_ratio = 0)
        for adj in result.monthly_adjustments:
            # budget_ratio = 0, budget_contribution = (0 - 1) * promo_sensitivity
            assert adj.promo_components["budget_contribution"] < 0

    def test_baseline_budget_not_divided_by_zero(self, trained_model_and_data):
        """Baseline budget is passed directly, not derived from scenario budget."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        from demand_forecast.scenarios.config import PromoConfig, ScenarioConfig

        scen = ScenarioConfig(
            name="zero_budget",
            promo=PromoConfig(budget_deviation=-1.0, intensity=0),
        )

        result = run_scenario_forecast(
            scenario=scen,
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        # Should complete without division by zero error
        # The baseline budget comes from original_future_df, not computed
        assert all(np.isfinite(adj.adjusted_revenue) for adj in result.monthly_adjustments)


class TestErrorHandling:
    """Tests error handling and integration with Phase 5.2."""

    def test_invalid_baseline_budget_raises(self, trained_model_and_data):
        """Non-finite baseline budget raises ValueError from Phase 5.2 validation."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        # Create future df with invalid marketing_budget (use iloc since index is not 0-based)
        bad_future = future_df.copy()
        bad_future.iloc[0, bad_future.columns.get_loc("marketing_budget")] = np.nan

        # Error comes from _validate_baseline_budget in adjustments.py
        with pytest.raises(ValueError, match="Baseline budget must be a finite number"):
            run_scenario_forecast(
                scenario=create_base_scenario(),
                historical_df=historical_df,
                original_future_df=bad_future,
                model=model,
                feature_names=feature_names,
            )

    def test_negative_baseline_budget_raises(self, trained_model_and_data):
        """Negative baseline budget raises ValueError from Phase 5.2 validation."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        bad_future = future_df.copy()
        bad_future.iloc[0, bad_future.columns.get_loc("marketing_budget")] = -1000

        with pytest.raises(ValueError, match="Baseline budget must be strictly positive"):
            run_scenario_forecast(
                scenario=create_base_scenario(),
                historical_df=historical_df,
                original_future_df=bad_future,
                model=model,
                feature_names=feature_names,
            )

    def test_scenario_config_validation_propagates(self, trained_model_and_data):
        """Invalid scenario config raises appropriate error at config creation."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        from demand_forecast.scenarios.config import PromoConfig, ScenarioConfig

        # budget_deviation outside allowed range - error at config creation
        with pytest.raises(ValueError, match="budget_deviation must be in"):
            bad_scenario = ScenarioConfig(
                name="bad",
                promo=PromoConfig(budget_deviation=2.0),  # > 1.0
            )
            # If config creation doesn't raise, forecast should also fail
            run_scenario_forecast(
                scenario=bad_scenario,
                historical_df=historical_df,
                original_future_df=future_df,
                model=model,
                feature_names=feature_names,
            )


class TestResultStructures:
    """Tests the result dataclass structures."""

    def test_scenario_forecast_result_structure(self, trained_model_and_data):
        """ScenarioForecastResult has all required fields."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        result = run_scenario_forecast(
            scenario=create_base_scenario(),
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        assert isinstance(result, ScenarioForecastResult)
        assert result.scenario_name == "base"
        assert isinstance(result.monthly_forecast, pd.DataFrame)
        assert isinstance(result.quarterly_forecast, pd.DataFrame)
        assert isinstance(result.annual_forecast, pd.DataFrame)
        assert isinstance(result.monthly_adjustments, tuple)
        assert len(result.monthly_adjustments) == 14

    def test_monthly_adjustment_detail_structure(self, trained_model_and_data):
        """MonthlyAdjustmentDetail has all decomposition fields."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        result = run_scenario_forecast(
            scenario=create_base_scenario(),
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        adj = result.monthly_adjustments[0]
        assert isinstance(adj, MonthlyAdjustmentDetail)
        assert isinstance(adj.month, str)
        assert isinstance(adj.quarter, int)
        assert isinstance(adj.model_prediction, float)
        assert isinstance(adj.total_adjustment, float)
        assert isinstance(adj.final_adjustment, float)
        assert isinstance(adj.cap_applied, bool)
        assert isinstance(adj.demand_marketing_effect, float)
        assert isinstance(adj.demand_marketing_components, dict)
        assert isinstance(adj.promo_effect, float)
        assert isinstance(adj.promo_components, dict)
        assert isinstance(adj.macro_impact, dict)
        assert isinstance(adj.adjusted_revenue, float)

    def test_scenario_forecast_collection_structure(self, trained_model_and_data):
        """ScenarioForecastCollection has all four forecasts."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        collection = run_all_scenario_forecasts(
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        assert isinstance(collection, ScenarioForecastCollection)
        assert isinstance(collection.model_reference, ScenarioForecastResult)
        assert isinstance(collection.optimistic, ScenarioForecastResult)
        assert isinstance(collection.base, ScenarioForecastResult)
        assert isinstance(collection.pessimistic, ScenarioForecastResult)


class TestFeatureParity:
    """Tests that feature engineering matches Phase 4 exactly."""

    def test_same_feature_columns_used(self, trained_model_and_data):
        """Scenario forecasts use exactly the same feature columns as training."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        result = run_scenario_forecast(
            scenario=create_base_scenario(),
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        # The model's predict() reindexes to feature_names with fill_value=0
        # If any feature column was missing, it would be filled with 0
        # This test ensures we don't get unexpected NaN predictions
        preds = result.monthly_forecast["forecast"].values
        assert all(np.isfinite(preds))
        assert all(preds > 0)

    def test_scenario_adjustments_do_not_change_model_reference_path(self, trained_model_and_data):
        """Different scenario adjustments leave model predictions unchanged."""
        model, feature_names, historical_df, future_df = trained_model_and_data

        base_scenario = create_base_scenario()
        result = run_scenario_forecast(
            scenario=base_scenario,
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        # The scenario outputs differ, but their underlying model predictions
        # must follow the same unadjusted recursive reference path.
        opt_result = run_scenario_forecast(
            scenario=create_optimistic_scenario(),
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
        )

        opt_model_preds = [item.model_prediction for item in opt_result.monthly_adjustments]
        base_model_preds = [item.model_prediction for item in result.monthly_adjustments]
        assert np.allclose(opt_model_preds, base_model_preds, atol=1e-10, rtol=0)
        assert not np.allclose(
            opt_result.monthly_forecast["forecast"].values,
            result.monthly_forecast["forecast"].values,
        )


def test_scenario_aggregates_mark_partial_calendar_periods(trained_model_and_data):
    model, feature_names, historical_df, future_df = trained_model_and_data
    result = run_scenario_forecast(
        scenario=create_base_scenario(),
        historical_df=historical_df,
        original_future_df=future_df,
        model=model,
        feature_names=feature_names,
    )

    assert result.quarterly_forecast["months_in_period"].tolist() == [2, 3, 3, 3, 3]
    assert result.quarterly_forecast["is_complete_period"].tolist() == [
        False,
        True,
        True,
        True,
        True,
    ]
    assert result.annual_forecast["months_in_period"].tolist() == [2, 12]
    assert result.annual_forecast["is_complete_period"].tolist() == [False, True]


class TestSelectedBaselineModelIntegration:
    """The scenario engine keeps model recursion separate from adjustments."""

    def test_all_scenarios_reuse_one_model_reference_path(
        self, trained_model_and_data, monkeypatch
    ):
        _, feature_names, historical_df, future_df = trained_model_and_data
        features = prepare_features(historical_df, "total_revenue")
        model = NaiveForecaster().fit(features.X, features.y)
        original_predict_recursive = model.predict_recursive
        calls = 0

        def counted_predict_recursive(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original_predict_recursive(*args, **kwargs)

        monkeypatch.setattr(model, "predict_recursive", counted_predict_recursive)
        horizon = 14
        run_all_scenario_forecasts(
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
            horizon=horizon,
        )

        assert calls == horizon

    def test_ridge_scenarios_share_unadjusted_model_predictions(self, trained_model_and_data):
        _, feature_names, historical_df, future_df = trained_model_and_data
        features = prepare_features(historical_df, "total_revenue")
        model = RidgeForecaster(alphas=[0.1, 1.0], cv=3).fit(features.X, features.y)

        collection = run_all_scenario_forecasts(
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
            horizon=14,
        )

        reference = collection.model_reference.monthly_forecast["forecast"].to_numpy()
        for scenario_result in (collection.optimistic, collection.base, collection.pessimistic):
            model_predictions = np.array(
                [item.model_prediction for item in scenario_result.monthly_adjustments]
            )
            assert np.allclose(model_predictions, reference, atol=1e-10, rtol=0)

    def test_naive_model_does_not_compound_previous_adjustment(self, trained_model_and_data):
        _, feature_names, historical_df, future_df = trained_model_and_data
        features = prepare_features(historical_df, "total_revenue")
        model = NaiveForecaster().fit(features.X, features.y)

        result = run_scenario_forecast(
            scenario=create_optimistic_scenario(),
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
            horizon=3,
        )

        adjustments = result.monthly_adjustments
        assert len(adjustments) == 3
        assert adjustments[0].model_prediction == pytest.approx(
            historical_df["total_revenue"].iloc[-1]
        )
        # Naive's next-step baseline stays on the unadjusted reference value.
        assert adjustments[1].model_prediction == pytest.approx(adjustments[0].model_prediction)
        assert adjustments[1].model_prediction != pytest.approx(adjustments[0].adjusted_revenue)

    @pytest.mark.parametrize(
        "model_factory",
        [
            NaiveForecaster,
            lambda: SeasonalNaiveForecaster(seasonality=12),
        ],
        ids=["naive", "seasonal-naive"],
    )
    def test_all_scenarios_share_unadjusted_model_predictions(
        self, trained_model_and_data, model_factory
    ):
        _, feature_names, historical_df, future_df = trained_model_and_data
        features = prepare_features(historical_df, "total_revenue")
        model = model_factory().fit(features.X, features.y)

        collection = run_all_scenario_forecasts(
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
            horizon=14,
        )

        reference = collection.model_reference.monthly_forecast["forecast"].to_numpy()
        for scenario_result in (collection.optimistic, collection.base, collection.pessimistic):
            model_predictions = np.array(
                [item.model_prediction for item in scenario_result.monthly_adjustments]
            )
            assert np.allclose(model_predictions, reference, atol=1e-10, rtol=0)

    @pytest.mark.parametrize(
        "model_factory",
        [
            NaiveForecaster,
            lambda: SeasonalNaiveForecaster(seasonality=12),
        ],
        ids=["naive", "seasonal-naive"],
    )
    def test_base_matches_selected_model_reference(self, trained_model_and_data, model_factory):
        _, feature_names, historical_df, future_df = trained_model_and_data
        features = prepare_features(historical_df, "total_revenue")
        model = model_factory().fit(features.X, features.y)

        collection = run_all_scenario_forecasts(
            historical_df=historical_df,
            original_future_df=future_df,
            model=model,
            feature_names=feature_names,
            horizon=14,
            model_name="test-baseline",
        )

        reference = collection.model_reference.monthly_forecast["forecast"].to_numpy()
        base = collection.base.monthly_forecast["forecast"].to_numpy()
        assert collection.model_name == "test-baseline"
        assert len(reference) == 14
        assert np.allclose(reference, base, atol=1e-10, rtol=0)
        assert collection.gb_reference is collection.model_reference
