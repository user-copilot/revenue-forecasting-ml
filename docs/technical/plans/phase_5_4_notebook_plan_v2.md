# Phase 5.4 Technical Plan (Updated): Forecasting Scenarios Notebook

**Target file:** `notebooks/04_forecasting_scenarios.ipynb`
**Based on analysis of:**
- `notebooks/02_modeling.ipynb` (Phase 4 GB training pipeline)
- `src/demand_forecast/scenarios/config.py`, `factors.py`, `adjustments.py`, `forecast.py` (Phase 5.1-5.3 APIs)
- `tests/test_scenarios_forecast.py` (expected behaviors and invariants)

---

## 1. Final Notebook Structure by Cells

| # | Cell Type | Section Title | Content |
|---|-----------|---------------|---------|
| 0 | Markdown | **Title & Overview** | Phase 5.4: Scenario Forecasting — 6 business outputs |
| 1 | Code | **Imports** | All imports (stdlib, project config, Phase 4, Phase 5 modules) |
| 2 | Code | **Data Loading & Splits** | `load_data_and_split()` — reproduce Phase 4: 94 historical / 14 future |
| 3 | Code | **GB Model Training** | `train_gb_model()` — exact Phase 4 reproduction on 94 months |
| 4 | Markdown | **Editable Input Parameters** | Documentation of all user-editable parameters |
| 5 | Code | **Editable Parameters Definition** | `EditableScenarioParams` dataclass with defaults (neutral zeros) |
| 6 | Code | **Parameter Instantiation** | User edits values here — single instantiation cell |
| 7 | Code | **Scenario Configuration Factory** | `build_scenario_configs(params)` → 3 `ScenarioConfig` objects |
| 8 | Code | **Run All Scenario Forecasts** | `run_all_scenario_forecasts()` → `ScenarioForecastCollection` |
| 9 | Code | **Output 1: Monthly Forecast Table** | 14×4 DataFrame (GB ref, Opt, Base, Pes) — `display()` |
| 10 | Code | **Output 2: Quarterly & Annual Comparisons** | Quarterly (5 rows) + Annual (2 rows) DataFrames — `display()` |
| 11 | Code | **Output 3: Historical + Forecast Chart** | Matplotlib: actual total_revenue (94 mo) + 4 scenario forecasts (14 mo) |
| 12 | Code | **Output 4: Scenario Comparison Chart** | Matplotlib: 4 lines (GB ref, Opt, Base, Pes) over 14-month horizon |
| 13 | Code | **Output 5: Factor Contribution Table** | Monthly decomposition per scenario (demand, marketing, promo, macro) |
| 14 | Code | **Output 6: Dynamic Business Interpretation** | Auto-generated text summary: key drivers, caps, scenario deltas |
| 15 | Code | **Verification: Base = GB Reference** | Assert `max_diff < 1e-10`, print result |

---

## 2. Six Business Outputs (Restored to Original Agreement)

| # | Output | Format | Key Requirements |
|---|--------|--------|------------------|
| **1** | **Monthly Forecast Table** | `pd.DataFrame` 14×4 | Index="YYYY-MM", columns=[gb_reference, optimistic, base, pessimistic]; `display()` |
| **2** | **Quarterly / Annual Comparisons** | Two `pd.DataFrame`s | Quarterly: 5 rows (Q4 2026 partial + Q1–Q4 2027); Annual: 2 rows (2026 Nov-Dec, 2027 full); `display()` |
| **3** | **Historical + Forecast Chart** | Matplotlib figure | **Actual** `total_revenue` (94 historical months) + 4 scenario lines (14 forecast months); distinct colors, legend |
| **4** | **Scenario Comparison Chart** | Matplotlib figure | 4 lines over 14-month horizon only (GB ref, Opt, Base, Pes); focused on forecast period |
| **5** | **Factor Contribution Table** | `dict[str, pd.DataFrame]` or combined | Per-scenario monthly breakdown: demand_contribution, marketing_contribution, interaction, promo_budget, promo_intensity, macro_market_demand, macro_marketing_effectiveness; included within relevant sections |
| **6** | **Dynamic Business Interpretation** | Markdown/text cell | Auto-generated: which factors drive differences, where caps bind, scenario ranking, Q4 2026 vs 2027 macro independence note |

---

## 3. Functions & Classes from Existing Modules (Used Verbatim)

### From `demand_forecast.config`
```python
from demand_forecast.config import config  # config.data, config.models.gb_params
```

### From `demand_forecast.data.generate`
```python
from demand_forecast.data.generate import generate_clean_data  # returns (df_clean, _)
```

### From `demand_forecast.data.features`
```python
from demand_forecast.data.features import prepare_features  # returns object with .X, .y, .feature_names
```

### From `demand_forecast.models.gb`
```python
from demand_forecast.models.gb import GBForecaster  # .fit(X, y), .predict(X)
```

### From `demand_forecast.scenarios.config`
```python
from demand_forecast.scenarios.config import (
    ScenarioConfig,           # dataclass: name, macro, promo, sensitivity, market_demand_override, marketing_effectiveness_override
    MacroConfig,              # dataclass: quarterly_scores{(year,q):{factor:score}}, monthly_market_demand_override{"YYYY-MM":val}, monthly_marketing_effectiveness_override{"YYYY-MM":val}, impact_matrix[[float]]
    PromoConfig,              # dataclass: budget_deviation, intensity, conversion_coeff
    SensitivityConfig,        # dataclass: demand_sensitivity, marketing_sensitivity, interaction_k, promo_sensitivity
    create_base_scenario,     # template (zero deviations)
    create_optimistic_scenario,
    create_pessimistic_scenario,
)
```

### From `demand_forecast.scenarios.factors`
```python
from demand_forecast.scenarios.factors import (
    calculate_factor_contributions,  # (macro_config, year, quarter, month) -> dict[factor, contribution]
    calculate_macro_impact,          # (scenario_config, year, quarter, month) -> MacroImpactResult
    MacroImpactResult,               # dataclass: year, quarter, month, raw_market_demand, raw_marketing_effectiveness, effective_market_demand, effective_marketing_effectiveness, market_demand_override_applied, marketing_effectiveness_override_applied
)
```

### From `demand_forecast.scenarios.adjustments`
```python
from demand_forecast.scenarios.adjustments import (
    calculate_demand_marketing_effect,   # (scenario_config, macro_impact) -> DemandMarketingResult
    calculate_promo_effect,              # (promo_config, sensitivity_config, baseline_budget) -> PromoResult
    calculate_total_adjustment,          # (scenario_config, year, quarter, month, baseline_budget) -> TotalAdjustmentResult
    DemandMarketingResult,               # .demand_contribution, .marketing_contribution, .interaction_contribution, .total_effect
    PromoResult,                         # .budget_contribution, .intensity_contribution, .promo_effect
    TotalAdjustmentResult,               # .total_adjustment, .final_adjustment, .cap_applied, .demand_marketing, .promo, .macro_impact
)
```

### From `demand_forecast.scenarios.forecast`
```python
from demand_forecast.scenarios.forecast import (
    run_all_scenario_forecasts,      # (historical_df, original_future_df, model, feature_names, scenarios) -> ScenarioForecastCollection
    run_scenario_forecast,           # single scenario
    _run_gb_reference_forecast,      # internal: GB reference with proper recursive features, no adjustments
    _run_recursive_forecast,         # internal: core recursive loop with adjustment_fn
    ScenarioForecastCollection,      # .gb_reference, .optimistic, .base, .pessimistic (all ScenarioForecastResult)
    ScenarioForecastResult,          # .scenario_name, .monthly_forecast, .quarterly_forecast, .annual_forecast, .monthly_adjustments
    MonthlyAdjustmentDetail,         # .month, .quarter, .gb_prediction, .total_adjustment, .final_adjustment, .cap_applied, .demand_marketing_effect, .demand_marketing_components, .promo_effect, .promo_components, .macro_impact, .adjusted_revenue
)
```

---

## 4. Key Implementation Details (Per Your Directives)

| Requirement | Implementation |
|-------------|----------------|
| **Macro scores: neutral zeros** | `EditableScenarioParams.macro_quarterly_scores = {}` (empty dict → all factors=0) |
| **Impact matrix: nested dict** | `MacroConfig.impact_matrix` accepts `list[list[float]]`; notebook passes `params.macro_impact_matrix` (default from config) |
| **Tables: display()** | All DataFrames shown via `display(df)` |
| **Base=GB verification: mandatory cell** | Cell 15: `verify_base_gb_equivalence(collection)` with `assert max_diff < 1e-10` |
| **GB training = Phase 4 exact** | `train_gb_model()` copies `02_modeling.ipynb` final model cell exactly: same data, features, params, fit |
| **GB reference architecture preserved** | Uses `run_all_scenario_forecasts()` which internally calls `_run_gb_reference_forecast()` (separate recursive history, no adjustments) + 3 independent `run_scenario_forecast()` calls |
| **Quarterly keys (year, quarter)** | `MacroConfig.quarterly_scores` uses `tuple[int,int]` keys; notebook passes `(2026,4)` and `(2027,4)` independently |
| **Historical chart: actual total_revenue** | Plot `historical_df["date"]` vs `historical_df["total_revenue"]` (not forecast_signal) |
| **Annual: 2026 partial + 2027 full** | Annual aggregation groups by `date.dt.year`; 2026 has 2 months, 2027 has 12 |

---

## 5. Editable Parameters (Section 4-6)

```python
@dataclass
class EditableScenarioParams:
    # === MACRO: Quarterly Scores (year, quarter) -> factor dict ===
    # Default: {} → all zeros. User adds entries for specific quarters.
    # Example: {(2026, 4): {"military_situation": 2, "tax_policy": -1, "economic_recovery_funding": 0}}
    macro_quarterly_scores: dict[tuple[int, int], dict[str, float]] = field(default_factory=dict)

    # === MACRO: Monthly Overrides (YYYY-MM) -> value ===
    # Takes precedence over quarterly scores for that month
    macro_monthly_market_demand_override: dict[str, float] = field(default_factory=dict)
    macro_monthly_marketing_effectiveness_override: dict[str, float] = field(default_factory=dict)

    # === MACRO: Impact Matrix (3 factors × 2 outputs) ===
    # Rows: [military_situation, tax_policy, economic_recovery_funding]
    # Cols: [market_demand, marketing_effectiveness]
    # Default from config.scenario_impact_matrix
    macro_impact_matrix: list[list[float]] = field(default_factory=lambda: [
        [0.8, 0.3],
        [-0.5, -0.2],
        [0.6, 0.4],
    ])

    # === SENSITIVITY (shared across scenarios) ===
    demand_sensitivity: float = 0.30
    marketing_sensitivity: float = 0.20
    interaction_k: float = 0.10
    promo_sensitivity: float = 0.15

    # === OPTIMISTIC SCENARIO ===
    opt_promo_budget_deviation: float = 0.15
    opt_promo_intensity: int = 2
    opt_market_demand_override: Optional[float] = 0.05
    opt_marketing_effectiveness_override: float = 0.03

    # === BASE SCENARIO (must remain zero for GB equivalence) ===
    base_promo_budget_deviation: float = 0.0
    base_promo_intensity: int = 0
    base_market_demand_override: Optional[float] = None
    base_marketing_effectiveness_override: float = 0.0

    # === PESSIMISTIC SCENARIO ===
    pes_promo_budget_deviation: float = -0.20
    pes_promo_intensity: int = 0
    pes_market_demand_override: Optional[float] = -0.05
    pes_marketing_effectiveness_override: float = -0.03
```

---

## 6. Verification Checklist (Post-Run)

Cell 15 + optional verification cell:

```python
def verify_notebook_outputs(collection):
    # 1. Structure
    assert len(collection.gb_reference.monthly_forecast) == 14
    assert len(collection.gb_reference.monthly_adjustments) == 0
    for s in ["optimistic", "base", "pessimistic"]:
        assert len(getattr(collection, s).monthly_forecast) == 14
        assert len(getattr(collection, s).monthly_adjustments) == 14

    # 2. Dates
    dates = collection.gb_reference.monthly_forecast["date"].values
    assert dates[0] == np.datetime64("2026-11-01")
    assert dates[-1] == np.datetime64("2027-12-01")

    # 3. Quarters
    quarters = collection.gb_reference.quarterly_forecast["quarter"].values
    assert list(quarters) == ["2026Q4", "2027Q1", "2027Q2", "2027Q3", "2027Q4"]

    # 4. Annual
    years = collection.gb_reference.annual_forecast["year"].values
    assert list(years) == [2026, 2027]

    # 5. Base/GB equivalence (CRITICAL)
    max_diff = verify_base_gb_equivalence(collection)
    print(f"✓ Base/GB equivalence: max_diff = {max_diff:.2e} < 1e-10")

    # 6. Scenario ordering
    opt_mean = collection.optimistic.monthly_forecast["forecast"].mean()
    base_mean = collection.base.monthly_forecast["forecast"].mean()
    pes_mean = collection.pessimistic.monthly_forecast["forecast"].mean()
    assert opt_mean > base_mean > pes_mean
    print(f"✓ Ordering: Opt({opt_mean:.0f}) > Base({base_mean:.0f}) > Pes({pes_mean:.0f})")

    # 7. Cap enforcement
    for name in ["optimistic", "base", "pessimistic"]:
        for adj in getattr(collection, name).monthly_adjustments:
            assert -0.20 <= adj.final_adjustment <= 0.20
    print("✓ Cap enforcement verified")

    print("\n✅ ALL VERIFICATIONS PASSED")
```

---

## 7. Limitations & Ambiguities (Resolved)

| Issue | Resolution |
|-------|------------|
| No ipywidgets | Static dataclass; user edits Cell 6 values directly |
| Partial Q4 2026 | Quarterly table shows 5 rows; labeled "Q4 2026 (partial)" |
| Annual 2026 partial | Annual table shows 2026 (Nov-Dec) and 2027 (full); interpretation notes this |
| Base=GB <1e-10 | Uses `_run_gb_reference_forecast()` (same recursive logic, no adjustments); verified |
| No retraining | Trains only on 94-month historical; 14-month future used for recursive features only |
| Year validation | MacroConfig accepts any positive int; notebook uses 2026/2027 from data |
| Dynamic interpretation | Output 6 generates text from actual results |
| Monthly override precedence | `MacroConfig.get_factor_score()` handles it; used throughout chain |
| Recursive history independence | `run_scenario_forecast` creates fresh history copy per scenario |
| Phase 5.1-5.3 semantics | All calculation functions used verbatim |

---

## 8. Historical Next Steps (Superseded by Addendum 9)

1. **Create notebook** with 16 cells per structure above
2. **Implement Cells 1-3** (imports, data, GB training) — copy from 02_modeling.ipynb
3. **Implement Cells 4-7** (editable params, factory)
4. **Implement Cell 8** (run forecasts)
5. **Implement Cells 9-14** (6 business outputs)
6. **Implement Cell 15** (verification)
7. **Run end-to-end** and verify all outputs + existing test suite

This original GB-only plan has been executed and superseded by Addendum 9.

---

## 9. Addendum — Horizon-Specific Model Selection Integration (2026-12-07)

> **Partially superseded by Addendum 10 (2026-12-08).** The horizon-specific model-selection contract in this addendum remains current. Its scenario-specific recursive-history behavior is historical and has been replaced by Independent Adjustment.

This addendum supersedes the earlier GB-only assumptions in this plan and in the original Phase 5.4 notebook design.

### Selection and training contract

- Phase 5.4 reproduces the current Phase 4 validation settings: Development=82 months, initial training=48 months, horizons 1/3/12, gap=0, non-overlapping windows (step=horizon).
- Each horizon selects its own candidate by Validation MAE. Final Test is not used.
- Current Development=82 result: Gradient Boosting wins 1m (34 windows) and 3m (11 windows); Naive wins 12m (2 windows).
- The 12m winner is refit on all 94 observed historical months and drives the single coherent 14-month scenario path. Months 13–14 continue the same model; different horizon forecasts are not stitched together.
- The 12m result is low-confidence because only two non-overlapping validation windows are available. The notebook must display the window count and warning.

### Scenario engine integration

- ScenarioForecastCollection.model_reference replaces the GB-specific reference concept; model_name identifies the selected model. gb_reference remains a compatibility alias only.
- MonthlyAdjustmentDetail.model_prediction names the unadjusted prediction from the selected model; gb_prediction remains a compatibility alias only.
- Recursive scenario forecasts call the model one-step predict_recursive() method with the current scenario-specific history when available. This is required for Naive and Seasonal Naive and ensures adjusted values feed into the next step. Generic models without that method use the existing feature/predict fallback.
- The Base scenario (zero adjustments) must match the selected-model reference within 1e-10 for all supported model families.
- Optimistic, Base and Pessimistic scenarios retain independent recursive histories; quarter/year aggregation and partial-period metadata remain unchanged.

### Verification performed

- The 16-cell Phase 5.4 notebook was executed end-to-end for Development=82. No cell errors.
- Selected 12m model: Naive; all three scenario paths and the 14-month model reference produced 14 rows.
- Base vs selected-model reference: max absolute difference 0.00e+00.
- Added integration tests for Naive and Seasonal Naive scenario recursion and reference equivalence.
- The Phase 5 scenario test module passed 34 tests after the integration changes.
- Full project suite: 422 passed; coverage 92%.\n- Ruff lint and format checks: PASS (39 files).\n- mypy: PASS, 0 errors in 27 source files.\n- Notebook JSON validation and end-to-end execution: PASS; no cell errors.\n- git diff --check: PASS.

Git commit and push remain separate actions and are not performed as part of this integration.


## 10. Independent Adjustment semantics (2026-12-08)

This section supersedes the scenario-history behavior described in Addendum 9. The horizon-specific model-selection contract remains unchanged.

### Approved business rule

- Build one unadjusted, recursively generated Selected-Model Reference path.
- For each scenario `s` and month `t`, calculate `ScenarioRevenue[s,t] = ModelReference[t] × (1 + FinalAdjustment[s,t])`.
- The model's recursive history advances using the unadjusted Reference prediction only. Scenario-adjusted revenue is never inserted into that history.
- Each month's adjustment is independent of prior scenario deviations; the percentage effect does not compound from month to month.
- Base has zero adjustments and must match Model Reference within `1e-10`. The existing ±20% cap and all adjustment decomposition fields remain in force.

### Implementation

- `_run_recursive_forecast()` now creates only the unadjusted model-reference path.
- `run_all_scenario_forecasts()` calculates that path once and passes it to `_build_scenario_forecast_from_reference()` for Optimistic, Base and Pessimistic.
- `run_scenario_forecast()` preserves its public interface; when called independently, it creates its own reference path and applies the requested scenario.
- The `MonthlyAdjustmentDetail.model_prediction` field remains the corresponding unadjusted Reference value; `adjusted_revenue` is the scenario output for that month.

### Verification

- Scenario test module: **38 passed**. Tests cover Naive, Seasonal Naive, GB and Ridge model-reference behavior, no-compounding semantics, Base/reference equality and one-reference-path reuse.
- Full project test suite: **426 passed**; coverage **92%**.
- Ruff check/format and mypy for `src/demand_forecast/scenarios`: PASS.
- `notebooks/04_forecasting_scenarios.ipynb` executed end-to-end: 14 code cells executed, no cell errors. The notebook now verifies that every scenario's `model_prediction` series equals the shared Model Reference.
- Development=82 remains unchanged: 12m winner Naive, Validation MAE 165,107, based on two non-overlapping windows (low-confidence warning retained).
- 2027 annual outputs after independent adjustments: Model Reference/Base **$21.003M**, Optimistic **$22.153M**, Pessimistic **$19.948M**.

No commit or push was performed.
