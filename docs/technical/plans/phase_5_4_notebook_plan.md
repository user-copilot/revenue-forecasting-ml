# Phase 5.4 Technical Plan: Forecasting Scenarios Notebook

> Historical design note (2026-12-07): This original plan describes the GB-only Phase 5.4 design. It is superseded by phase_5_4_notebook_plan_v2.md, Addendum 9, which integrates horizon-specific model selection and the 12m-selected model.

**Target file:** `notebooks/04_forecasting_scenarios.ipynb`
**Based on analysis of:** 
- `notebooks/02_modeling.ipynb` (Phase 4 GB training pipeline)
- `src/demand_forecast/scenarios/config.py`, `factors.py`, `adjustments.py`, `forecast.py` (Phase 5.1-5.3 APIs)
- `tests/test_scenarios_forecast.py` (expected behaviors and invariants)

---

## 1. Notebook Structure by Cells/Sections

| Section | Cell Type | Description |
|---------|-----------|-------------|
| **0** | Markdown | Title, purpose, and Phase 5.4 overview |
| **1** | Markdown + Code | Imports and configuration |
| **2** | Code | **Data Loading & Splits** — reproduce Phase 4 data generation, 94/14 split |
| **3** | Code | **GB Model Training** — reproduce Phase 4 GBForecaster training on historical 94 months |
| **4** | Markdown | **Editable Input Parameters** — organized parameter blocks with defaults |
| **5** | Code | **Scenario Configuration Factory** — build 3 ScenarioConfig objects from editable params |
| **6** | Code | **Run All Scenario Forecasts** — call `run_all_scenario_forecasts()` |
| **7** | Code | **Output 1: Monthly Forecast Table** — 14 rows × 4 scenarios (GB ref, Opt, Base, Pes) |
| **8** | Code | **Output 2: Quarterly Forecast Table** — 5 quarters (Q4 2026 partial + Q1–Q4 2027) |
| **9** | Code | **Output 3: Annual Forecast Table** — 2026 (partial) + 2027 only |
| **10** | Code | **Output 4: Monthly Adjustment Decomposition** — 14 months × 3 scenarios (excl. GB ref) |
| **11** | Code | **Output 5: Quarterly Adjustment Summary** — per-quarter avg adjustments |
| **12** | Code | **Output 6: Base vs GB Reference Verification** — max diff < 1e-10 assertion |
| **13** | Markdown | Interpretation guidance & limitations |

---

## 2. Functions/Classes Per Section

### Section 1: Imports
```python
# Standard
import numpy as np
import pandas as pd

# Project config & data
from demand_forecast.config import config
from demand_forecast.data.generate import generate_clean_data
from demand_forecast.data.features import prepare_features

# Phase 4 model
from demand_forecast.models.gb import GBForecaster

# Phase 5 scenario modules
from demand_forecast.scenarios.config import (
    ScenarioConfig, MacroConfig, PromoConfig, SensitivityConfig,
    create_base_scenario, create_optimistic_scenario, create_pessimistic_scenario
)
from demand_forecast.scenarios.forecast import (
    run_all_scenario_forecasts,
    ScenarioForecastCollection,
    ScenarioForecastResult,
    MonthlyAdjustmentDetail,
)
```

### Section 2: Data Loading & Splits (reproduces Phase 4)
```python
def load_data_and_split():
    """Reproduce Phase 4 data pipeline exactly."""
    df_clean, _ = generate_clean_data(config.data)
    
    historical_df = df_clean[df_clean["is_historical"] == 1].copy()
    future_df = df_clean[df_clean["is_forecast"] == 1].copy()
    
    assert len(historical_df) == 94
    assert len(future_df) == 14
    assert list(future_df["date"].dt.strftime("%Y-%m")) == [
        "2026-11", "2026-12",
        "2027-01", "2027-02", "2027-03",
        "2027-04", "2027-05", "2027-06",
        "2027-07", "2027-08", "2027-09",
        "2027-10", "2027-11", "2027-12",
    ]
    
    return historical_df, future_df
```

### Section 3: GB Model Training (reproduces Phase 4)
```python
def train_gb_model(historical_df):
    """Train GBForecaster on historical 94 months — identical to Phase 4 final model."""
    model = GBForecaster(params=config.models.gb_params.copy())
    features = prepare_features(historical_df, "total_revenue")
    model.fit(features.X, features.y)
    return model, features.feature_names
```

### Section 4: Editable Input Parameters (dataclass-based, Python dicts)

```python
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class EditableScenarioParams:
    """All user-editable parameters for the three scenarios."""
    
    # === MACRO: Quarterly Scores (year, quarter) -> factor dict ===
    # Default: all zeros (neutral). Override specific quarters as needed.
    macro_quarterly_scores: dict[tuple[int, int], dict[str, float]] = field(default_factory=dict)
    
    # === MACRO: Monthly Overrides (YYYY-MM) -> value ===
    # Takes precedence over quarterly scores for that specific month
    macro_monthly_market_demand_override: dict[str, float] = field(default_factory=dict)
    macro_monthly_marketing_effectiveness_override: dict[str, float] = field(default_factory=dict)
    
    # === MACRO: Impact Matrix (editable 3x3 coefficients) ===
    # Rows: [military_situation, tax_policy, economic_recovery_funding]
    # Cols: [market_demand, marketing_effectiveness]
    # Default = config.scenario_impact_matrix values
    macro_impact_matrix: list[list[float]] = field(default_factory=lambda: [
        [0.8, 0.3],   # military -> demand, marketing
        [-0.5, -0.2], # tax -> demand, marketing
        [0.6, 0.4],   # funding -> demand, marketing
    ])
    
    # === SENSITIVITY (shared across scenarios) ===
    demand_sensitivity: float = 0.30
    marketing_sensitivity: float = 0.20
    interaction_k: float = 0.10
    promo_sensitivity: float = 0.15
    
    # === OPTIMISTIC SCENARIO ===
    opt_promo_budget_deviation: float = 0.15   # +15% budget
    opt_promo_intensity: int = 2               # high intensity
    opt_market_demand_override: Optional[float] = 0.05  # +5 pp
    opt_marketing_effectiveness_override: float = 0.03  # +3 pp
    
    # === BASE SCENARIO (must remain zero for GB equivalence) ===
    base_promo_budget_deviation: float = 0.0
    base_promo_intensity: int = 0
    base_market_demand_override: Optional[float] = None  # None = use macro
    base_marketing_effectiveness_override: float = 0.0
    
    # === PESSIMISTIC SCENARIO ===
    pes_promo_budget_deviation: float = -0.20  # -20% budget
    pes_promo_intensity: int = 0               # no promo
    pes_market_demand_override: Optional[float] = -0.05  # -5 pp
    pes_marketing_effectiveness_override: float = -0.03  # -3 pp
```

### Section 5: Scenario Configuration Factory

```python
def build_scenario_configs(params: EditableScenarioParams) -> dict[str, ScenarioConfig]:
    """Build three ScenarioConfig objects from editable parameters."""
    
    # MacroConfig with custom impact matrix
    macro_config = MacroConfig(
        quarterly_scores=params.macro_quarterly_scores,
        monthly_market_demand_override=params.macro_monthly_market_demand_override,
        monthly_marketing_effectiveness_override=params.macro_monthly_marketing_effectiveness_override,
        impact_matrix=params.macro_impact_matrix,
    )
    
    # Shared SensitivityConfig
    sensitivity = SensitivityConfig(
        demand_sensitivity=params.demand_sensitivity,
        marketing_sensitivity=params.marketing_sensitivity,
        interaction_k=params.interaction_k,
        promo_sensitivity=params.promo_sensitivity,
    )
    
    # Optimistic
    optimistic = ScenarioConfig(
        name="optimistic",
        macro=macro_config,
        promo=PromoConfig(
            budget_deviation=params.opt_promo_budget_deviation,
            intensity=params.opt_promo_intensity,
            conversion_coeff=0.1,  # default from config
        ),
        sensitivity=sensitivity,
        market_demand_override=params.opt_market_demand_override,
        marketing_effectiveness_override=params.opt_marketing_effectiveness_override,
    )
    
    # Base (zero deviations — critical for GB equivalence)
    base = ScenarioConfig(
        name="base",
        macro=macro_config,
        promo=PromoConfig(
            budget_deviation=params.base_promo_budget_deviation,
            intensity=params.base_promo_intensity,
            conversion_coeff=0.1,
        ),
        sensitivity=sensitivity,
        market_demand_override=params.base_market_demand_override,
        marketing_effectiveness_override=params.base_marketing_effectiveness_override,
    )
    
    # Pessimistic
    pessimistic = ScenarioConfig(
        name="pessimistic",
        macro=macro_config,
        promo=PromoConfig(
            budget_deviation=params.pes_promo_budget_deviation,
            intensity=params.pes_promo_intensity,
            conversion_coeff=0.1,
        ),
        sensitivity=sensitivity,
        market_demand_override=params.pes_market_demand_override,
        marketing_effectiveness_override=params.pes_marketing_effectiveness_override,
    )
    
    return {
        "optimistic": optimistic,
        "base": base,
        "pessimistic": pessimistic,
    }
```

### Section 6: Run All Scenario Forecasts
```python
def run_forecasts(historical_df, future_df, model, feature_names, scenarios):
    """Execute Phase 5.3 forecasting pipeline."""
    collection = run_all_scenario_forecasts(
        historical_df=historical_df,
        original_future_df=future_df,
        model=model,
        feature_names=feature_names,
        scenarios=scenarios,
    )
    return collection
```

### Section 7: Output 1 — Monthly Forecast Table
```python
def build_monthly_forecast_table(collection: ScenarioForecastCollection) -> pd.DataFrame:
    """14 rows × 4 scenarios (GB ref, Opt, Base, Pes). Separate unit columns."""
    rows = []
    for i in range(14):
        date = collection.gb_reference.monthly_forecast.iloc[i]["date"]
        month_str = date.strftime("%Y-%m")
        row = {"month": month_str, "date": date}
        
        # GB Reference (no adjustments)
        row["gb_reference"] = collection.gb_reference.monthly_forecast.iloc[i]["forecast"]
        
        # Three scenarios
        for name in ["optimistic", "base", "pessimistic"]:
            scen_result = getattr(collection, name)
            row[name] = scen_result.monthly_forecast.iloc[i]["forecast"]
        
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.set_index("month", inplace=True)
    return df
```

### Section 8: Output 2 — Quarterly Forecast Table (5 Quarters)
```python
def build_quarterly_forecast_table(collection: ScenarioForecastCollection) -> pd.DataFrame:
    """5 quarters: Q4 2026 (partial, 2 months) + Q1–Q4 2027 (full)."""
    # Quarterly forecast DataFrames already have quarter_str like "2026Q4", "2027Q1"
    quarters = ["2026Q4", "2027Q1", "2027Q2", "2027Q3", "2027Q4"]
    
    rows = []
    for q in quarters:
        row = {"quarter": q}
        
        # GB Reference
        gb_q = collection.gb_reference.quarterly_forecast
        row["gb_reference"] = gb_q[gb_q["quarter"] == q]["quarterly_forecast"].values[0]
        
        for name in ["optimistic", "base", "pessimistic"]:
            scen_q = getattr(collection, name).quarterly_forecast
            row[name] = scen_q[scen_q["quarter"] == q]["quarterly_forecast"].values[0]
        
        rows.append(row)
    
    return pd.DataFrame(rows).set_index("quarter")
```

### Section 9: Output 3 — Annual Forecast Table (2026 partial + 2027 only)
```python
def build_annual_forecast_table(collection: ScenarioForecastCollection) -> pd.DataFrame:
    """Annual totals: 2026 (Nov-Dec only) and 2027 (full year)."""
    rows = []
    for year in [2026, 2027]:
        row = {"year": year}
        
        gb_a = collection.gb_reference.annual_forecast
        row["gb_reference"] = gb_a[gb_a["year"] == year]["annual_forecast"].values[0]
        
        for name in ["optimistic", "base", "pessimistic"]:
            scen_a = getattr(collection, name).annual_forecast
            row[name] = scen_a[scen_a["year"] == year]["annual_forecast"].values[0]
        
        rows.append(row)
    
    return pd.DataFrame(rows).set_index("year")
```

### Section 10: Output 4 — Monthly Adjustment Decomposition
```python
def build_monthly_adjustment_table(collection: ScenarioForecastCollection) -> dict[str, pd.DataFrame]:
    """Per-scenario (Opt/Base/Pes) 14-month adjustment breakdown.
    Returns dict of DataFrames, one per scenario.
    """
    tables = {}
    for name in ["optimistic", "base", "pessimistic"]:
        scen_result = getattr(collection, name)
        rows = []
        for adj in scen_result.monthly_adjustments:
            row = {
                "month": adj.month,
                "quarter": adj.quarter,
                "gb_prediction": adj.gb_prediction,
                "total_adjustment": adj.total_adjustment,
                "final_adjustment": adj.final_adjustment,
                "cap_applied": adj.cap_applied,
                "demand_marketing_effect": adj.demand_marketing_effect,
                "demand_contribution": adj.demand_marketing_components["demand_contribution"],
                "marketing_contribution": adj.demand_marketing_components["marketing_contribution"],
                "interaction_contribution": adj.demand_marketing_components["interaction_contribution"],
                "promo_effect": adj.promo_effect,
                "budget_contribution": adj.promo_components["budget_contribution"],
                "intensity_contribution": adj.promo_components["intensity_contribution"],
                "effective_market_demand": adj.macro_impact["effective_market_demand"],
                "effective_marketing_effectiveness": adj.macro_impact["effective_marketing_effectiveness"],
                "market_demand_override_applied": adj.macro_impact["market_demand_override_applied"],
                "marketing_effectiveness_override_applied": adj.macro_impact["marketing_effectiveness_override_applied"],
                "adjusted_revenue": adj.adjusted_revenue,
            }
            rows.append(row)
        tables[name] = pd.DataFrame(rows).set_index("month")
    return tables
```

### Section 11: Output 5 — Quarterly Adjustment Summary
```python
def build_quarterly_adjustment_summary(monthly_tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Average final_adjustment per quarter per scenario."""
    rows = []
    quarters = ["2026Q4", "2027Q1", "2027Q2", "2027Q3", "2027Q4"]
    quarter_months = {
        "2026Q4": ["2026-11", "2026-12"],
        "2027Q1": ["2027-01", "2027-02", "2027-03"],
        "2027Q2": ["2027-04", "2027-05", "2027-06"],
        "2027Q3": ["2027-07", "2027-08", "2027-09"],
        "2027Q4": ["2027-10", "2027-11", "2027-12"],
    }
    
    for q in quarters:
        row = {"quarter": q}
        months = quarter_months[q]
        for name in ["optimistic", "base", "pessimistic"]:
            df = monthly_tables[name]
            row[f"{name}_avg_adj"] = df.loc[months, "final_adjustment"].mean()
            row[f"{name}_cap_rate"] = df.loc[months, "cap_applied"].mean()
        rows.append(row)
    
    return pd.DataFrame(rows).set_index("quarter")
```

### Section 12: Output 6 — Base vs GB Reference Verification
```python
def verify_base_gb_equivalence(collection: ScenarioForecastCollection) -> float:
    """Assert max diff < 1e-10. Return max diff for display."""
    gb_preds = collection.gb_reference.monthly_forecast["forecast"].values
    base_preds = collection.base.monthly_forecast["forecast"].values
    max_diff = np.max(np.abs(gb_preds - base_preds))
    
    assert max_diff < 1e-10, f"Base/GB equivalence FAILED: max diff = {max_diff:.2e}"
    return max_diff
```

---

## 3. GB Training Reproduction from Phase 4

The notebook **must exactly reproduce** the Phase 4 final model training:

| Step | Phase 4 Code (02_modeling.ipynb) | Notebook 04 Reproduction |
|------|----------------------------------|--------------------------|
| Data generation | `generate_clean_data(config.data)` | Identical call |
| Split | `is_historical==1` (94) / `is_forecast==1` (14) | Identical |
| Features | `prepare_features(historical_df, "total_revenue")` | Identical |
| Model | `GBForecaster(params=config.models.gb_params.copy())` | Identical |
| Fit | `model.fit(features.X, features.y)` | Identical |
| Feature names | `features.feature_names` | Passed to forecast |

**No retraining on test/future data** — the 94-month historical is the only training set. The 14-month future is used only for recursive feature construction (lags/rolling features use scenario-adjusted predictions).

---

## 4. Editable Input Parameters Organization

All user-facing parameters are grouped in `EditableScenarioParams` dataclass (Section 4 above). Key design decisions:

| Category | Parameters | Notes |
|----------|------------|-------|
| **Macro Quarterly** | `macro_quarterly_scores: dict[(year, quarter), dict[factor, score]]` | Tuple keys enable Q4 2026 vs Q4 2027 independence |
| **Macro Monthly Overrides** | `macro_monthly_market_demand_override`, `macro_monthly_marketing_effectiveness_override` | "YYYY-MM" keys, takes precedence over quarterly |
| **Macro Impact Matrix** | `macro_impact_matrix: list[list[float]]` | 3×2 editable; rows=factors, cols=[demand, marketing] |
| **Sensitivity** | 4 floats (demand, marketing, interaction_k, promo) | Shared across all 3 scenarios |
| **Optimistic** | promo_budget_deviation, promo_intensity, market_demand_override, marketing_effectiveness_override | Positive biases |
| **Base** | All zeros / None | **Must remain zero** for GB equivalence |
| **Pessimistic** | Negative biases | Mirror of optimistic |

**Default values** match the template scenarios in `config.py` (`create_optimistic_scenario()`, etc.).

---

## 5. Six Outputs Calculation & Display

| Output | Format | Key Requirements |
|--------|--------|------------------|
| **1. Monthly Forecast** | `pd.DataFrame` 14×4 | Index="YYYY-MM", columns=[gb_reference, optimistic, base, pessimistic], separate unit columns |
| **2. Quarterly Forecast** | `pd.DataFrame` 5×4 | Index=["2026Q4","2027Q1","2027Q2","2027Q3","2027Q4"], Q4 2026 is partial (2 months) |
| **3. Annual Forecast** | `pd.DataFrame` 2×4 | Index=[2026, 2027], 2026 is Nov-Dec only |
| **4. Monthly Adjustments** | `dict[str, pd.DataFrame]` | One DataFrame per scenario (excl. GB ref), 14 rows × full decomposition |
| **5. Quarterly Adj Summary** | `pd.DataFrame` 5×6 | Avg final_adjustment + cap_rate per scenario per quarter |
| **6. Base vs GB Verification** | Scalar + assertion | `max_diff < 1e-10`, print "✓ PASS: max_diff = X.XXe-XX" |

**Display:** Use `display(df)` for tables. No `ipywidgets`, no interactive controls — pure static outputs.

---

## 6. Post-Creation Verification Tests

After notebook creation, run these checks (can be a separate verification cell or script):

```python
# Verification checklist (run after notebook execution)
def verify_notebook_outputs(collection):
    """Comprehensive post-run verification."""
    
    # 1. Structural checks
    assert len(collection.gb_reference.monthly_forecast) == 14
    assert len(collection.gb_reference.monthly_adjustments) == 0
    assert all(len(getattr(collection, s).monthly_forecast) == 14 for s in ["optimistic", "base", "pessimistic"])
    assert all(len(getattr(collection, s).monthly_adjustments) == 14 for s in ["optimistic", "base", "pessimistic"])
    
    # 2. Date checks
    dates = collection.gb_reference.monthly_forecast["date"].values
    assert dates[0] == np.datetime64("2026-11-01")
    assert dates[-1] == np.datetime64("2027-12-01")
    
    # 3. Quarter checks
    quarters = collection.gb_reference.quarterly_forecast["quarter"].values
    assert list(quarters) == ["2026Q4", "2027Q1", "2027Q2", "2027Q3", "2027Q4"]
    
    # 4. Annual checks
    years = collection.gb_reference.annual_forecast["year"].values
    assert list(years) == [2026, 2027]
    
    # 5. Base/GB equivalence (CRITICAL)
    max_diff = verify_base_gb_equivalence(collection)
    print(f"✓ Base/GB equivalence: max_diff = {max_diff:.2e} < 1e-10")
    
    # 6. Scenario ordering (on average)
    opt_mean = collection.optimistic.monthly_forecast["forecast"].mean()
    base_mean = collection.base.monthly_forecast["forecast"].mean()
    pes_mean = collection.pessimistic.monthly_forecast["forecast"].mean()
    assert opt_mean > base_mean > pes_mean, "Scenario ordering violated"
    print(f"✓ Scenario ordering: Opt({opt_mean:.0f}) > Base({base_mean:.0f}) > Pes({pes_mean:.0f})")
    
    # 7. Cap enforcement
    for name in ["optimistic", "base", "pessimistic"]:
        for adj in getattr(collection, name).monthly_adjustments:
            assert -0.20 <= adj.final_adjustment <= 0.20
            if adj.cap_applied:
                assert abs(adj.total_adjustment) > 0.20
    print("✓ Cap enforcement verified")
    
    # 8. Q4 independence (if custom macro scores set)
    # (Manual check: inspect macro_impact.year in monthly_adjustments)
    
    # 9. Adjustment formula
    for name in ["optimistic", "base", "pessimistic"]:
        for adj in getattr(collection, name).monthly_adjustments:
            expected = adj.gb_prediction * (1.0 + adj.final_adjustment)
            assert np.isclose(adj.adjusted_revenue, expected, rtol=1e-10)
    print("✓ Adjustment formula verified")
    
    print("\n✅ ALL VERIFICATIONS PASSED")
```

---

## 7. Limitations & Ambiguities

| Issue | Description | Resolution in Plan |
|-------|-------------|-------------------|
| **No ipywidgets** | User explicitly requested no interactive controls | Static `EditableScenarioParams` dataclass; user edits Python values directly |
| **Partial Q4 2026 display** | Only 2 months (Nov-Dec) in Q4 2026 | Quarterly table shows 5 rows; annual 2026 is partial; clearly labeled |
| **Annual 2027 only for comparison** | User wants 2027 annual only | Annual table shows both 2026 (partial) and 2027; interpretation notes 2027 is full year |
| **Base=GB <1e-10** | Numerical precision requirement | Uses same recursive logic (`_run_recursive_forecast` with `adjustment_fn=None`); verified by test |
| **No model retraining** | Must not retrain on test/future | Only trains on 94-month historical; 14-month future used only for recursive features |
| **Year validation** | No hardcoded 2026-2027 range | `MacroConfig` and `calculate_macro_impact` accept any positive int year; notebook uses 2026/2027 from data |
| **Dynamic interpretation** | User: "not hardcoded values" | All scores/overrides are editable params with defaults; no magic numbers in calculation logic |
| **Monthly override precedence** | Monthly > quarterly | `MacroConfig.get_factor_score(year, quarter, month)` implements this; used throughout chain |
| **Recursive history independence** | Each scenario has own history | `run_scenario_forecast` calls `_run_recursive_forecast` with fresh history copy per scenario |
| **Phase 5.1-5.3 semantics preserved** | Migration must not change math | All calculation functions (`factors.py`, `adjustments.py`, `forecast.py`) used verbatim |

### Open Questions for User Confirmation

1. **Default macro scores**: Currently all zeros. Should defaults match `create_optimistic_scenario()` template values, or stay neutral (zeros)?
2. **Impact matrix editing**: 3×2 matrix — should notebook show it as editable 2D array or keep as nested list?
3. **Output formatting**: Should tables use `display()` (Jupyter rich) or `print(df.to_string())` (plain text)?
4. **Verification cell**: Include verification as final notebook cell, or separate script?

---

## Implementation Order

1. **Create notebook skeleton** with all markdown sections
2. **Implement Sections 1-3** (imports, data, GB training) — copy from 02_modeling.ipynb
3. **Implement Section 4** (EditableScenarioParams dataclass with defaults)
4. **Implement Section 5** (build_scenario_configs factory)
5. **Implement Section 6** (run_forecasts call)
6. **Implement Sections 7-12** (six outputs + verification)
7. **Run notebook end-to-end** and verify all outputs
8. **Run verification tests** (Section 6 checks)
9. **Run existing test suite** (`pytest tests/test_scenarios_forecast.py -v`) to ensure no regression

---

## Dependencies & Imports Summary

```python
# Notebook-level imports (single code cell at top)
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

from demand_forecast.config import config
from demand_forecast.data.generate import generate_clean_data
from demand_forecast.data.features import prepare_features
from demand_forecast.models.gb import GBForecaster
from demand_forecast.scenarios.config import (
    ScenarioConfig, MacroConfig, PromoConfig, SensitivityConfig,
    create_base_scenario, create_optimistic_scenario, create_pessimistic_scenario,
)
from demand_forecast.scenarios.forecast import (
    run_all_scenario_forecasts,
    ScenarioForecastCollection,
    ScenarioForecastResult,
    MonthlyAdjustmentDetail,
)
```

---

*Plan complete. Awaiting user approval before implementation begins.*