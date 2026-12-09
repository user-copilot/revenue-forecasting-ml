# Phase 5.2 Audit Report: Demand Forecasting Scenario Adjustments

> **Historical audit (2026-11-27).** This report records findings from the Phase 5.2 implementation at that date. Its findings and recommendations are a historical snapshot, not the current project status; subsequent fixes and the 2026-12-08 Independent Adjustment implementation are documented in `technical_audit_action_plan.md`.

**Project**: Demand Forecasting for a $20M Manufacturer  
**Scope**: `src/demand_forecast/scenarios/` + `tests/test_scenarios_*.py`  
**Audit Type**: Independent read-only verification against approved specification  
**Date**: 2026-11-27

---

## Executive Summary

| Verdict | **PASS WITH MINOR ISSUES** |
|---------|---------------------------|
| Critical Issues | 0 |
| High Issues | 1 |
| Medium Issues | 3 |
| Low Issues | 4 |

The implementation is **largely correct and well-structured**. The core formulas match the specification, validation is comprehensive, and tests cover the happy paths thoroughly. However, there is **one High-severity gap** (missing handling of zero/negative baseline budget) and several Medium/Low issues around design consistency and test depth.

---

## Detailed Findings

### 🔴 HIGH: Missing Zero/Negative Baseline Budget Handling

| Field | Value |
|-------|-------|
| **File** | `src/demand_forecast/scenarios/adjustments.py` |
| **Line** | 183 (`budget_ratio = 1.0 + promo_config.budget_deviation`) |
| **Spec Reference** | Section D: "корректную обработку нулевого или отрицательного BaselineBudget" |
| **Problem** | The promotional formula assumes baseline budget > 0. `BudgetRatio = 1 + BudgetDeviation` is mathematically undefined when baseline ≤ 0. The spec explicitly requires correct handling of this case. |
| **Consequence** | If synthetic data produces zero/negative marketing_budget (used as baseline), PromoIndex and PromoEffect calculations produce meaningless or misleading results. No validation or fallback exists. |
| **Test Coverage** | No test for zero/negative baseline budget (tests use deviation-only approach). |

---

### 🟡 MEDIUM: Marketing Effectiveness Override Hardcoded to 0.0 in Templates

| Field | Value |
|-------|-------|
| **File** | `src/demand_forecast/scenarios/config.py` |
| **Lines** | 391, 412, 433 (`marketing_effectiveness_override=0.0` in all three templates) |
| **Spec Reference** | Section B: "Marketing Effectiveness задаётся независимо для каждого сценария" + "значение по умолчанию Marketing Effectiveness = 0.0. Убедись, что оно не маскирует другие предусмотренные варианты расчёта" |
| **Problem** | Templates explicitly set `marketing_effectiveness_override=0.0` (not `None`). Since `get_marketing_effectiveness()` checks `is not None`, the override **is applied** even though the macro-derived value would also be 0.0 with default matrix. If a user provides a custom impact matrix with non-zero marketing_effectiveness coefficients, the template **silently overrides** it to 0.0. |
| **Consequence** | Custom matrix marketing effectiveness coefficients are ignored when using default scenario templates. Override flag `marketing_effectiveness_override_applied=True` in `MacroImpactResult` misleads about intent. |
| **Test Coverage** | Tests verify override works (`test_manual_marketing_effectiveness_override_replaces_calculated`) but don't test template behavior with custom matrix. |

---

### 🟡 MEDIUM: Promotional Budget Deviation Validation Range Too Wide

| Field | Value |
|-------|-------|
| **File** | `src/demand_forecast/scenarios/config.py` |
| **Line** | 42: `BUDGET_DEVIATION_RANGE = (-1.0, 1.0)` |
| **Spec Reference** | Section D: "бюджетные отклонения Optimistic +15%, Base 0%, Pessimistic −15%" |
| **Problem** | Validation allows -100% to +100% deviation, but spec only defines ±15% for initial scenarios. While flexibility is fine, the wide range combined with `budget_ratio = 1 + deviation` allows `budget_ratio` near 0 (at -100%) or 2.0 (at +100%), which may produce extreme PromoEffects not contemplated in the design. |
| **Consequence** | Users can set extreme deviations without warning. No semantic validation that deviations align with scenario intent. |
| **Test Coverage** | Tests verify boundary rejection at ±1.5 but accept ±1.0. |

---

### 🟡 MEDIUM: No Validation That Macro Impact Clipping Happens Before Override Check (Ordering)

| Field | Value |
|-------|-------|
| **File** | `src/demand_forecast/scenarios/factors.py` |
| **Lines** | 129-148 (clipping at 130-131, override check at 134-148) |
| **Spec Reference** | Section A: "Результат Market Demand ограничен диапазоном −10%...+10%" + Section B: override behavior |
| **Problem** | Clipping is correctly applied to raw macro-derived values **before** override check. However, the override replaces the **clipped** value, not the raw value. This is correct per spec, but the test `test_manual_market_demand_override_replaces_calculated` only verifies override wins, not that clipping happened first on the raw path. |
| **Consequence** | Low practical impact (logic is correct), but test doesn't fully verify the specified order of operations. |
| **Test Coverage** | Partial - tests override precedence but not clipping-before-override sequence explicitly. |

---

### 🟢 LOW: Boolean Rejection Error Messages Inconsistent

| Field | Value |
|-------|-------|
| **File** | `src/demand_forecast/scenarios/config.py` |
| **Lines** | 56-59, 70-73, 84-87, 114-117, 763-764 |
| **Spec Reference** | Section 3: "обработку NaN, Infinity и некорректных типов" |
| **Problem** | Error messages for boolean rejection vary: "must be an integer, not boolean" (macro scores), "must be a numeric value, not boolean" (float params), "must be numeric, not boolean" (impact matrix). Inconsistent phrasing. |
| **Consequence** | Minor UX inconsistency for developers. |
| **Test Coverage** | Tests exist for all boolean rejection cases (`TestNumericValidation`). |

---

### 🟢 LOW: PromoEffect Decomposition Commented Assert

| Field | Value |
|-------|-------|
| **File** | `src/demand_forecast/scenarios/adjustments.py` |
| **Lines** | 201-203 |
| **Spec Reference** | Section D: "формулу PromoEffect = (PromoIndex − 1) × PromoSensitivity" + decomposition |
| **Problem** | Lines 201-203 contain a commented-out assert that would verify decomposition correctness at runtime. The math is verified in tests but not enforced in production code. |
| **Consequence** | If formula changes, decomposition drift would only be caught by tests, not at runtime. |
| **Test Coverage** | `test_exact_budget_intensity_decomposition` and `test_decomposition_matches_formula` verify this. |

---

### 🟢 LOW: Scenario Template Sensitivity Values Not Validated Against Ranges in Tests

| Field | Value |
|-------|-------|
| **File** | `tests/test_scenarios_config.py` |
| **Lines** | 419-444, 446-470, 472-496 |
| **Spec Reference** | Section C: Sensitivity ranges |
| **Problem** | Tests verify exact values match specification but don't explicitly assert they fall within the declared ranges (e.g., `DEMAND_SENSITIVITY_RANGE`). If ranges change, templates could become invalid without test failure. |
| **Consequence** | Maintenance risk if ranges are updated independently. |
| **Test Coverage** | Values tested exactly but not cross-checked against range constants. |

---

### 🟢 LOW: Test Implementation vs Behavior - Formula Repetition

| Field | Value |
|-------|-------|
| **File** | `tests/test_scenarios_adjustments.py` |
| **Lines** | 70, 93, 117, 168, 182, 196, 263, 281, 298, 329, 352, etc. |
| **Spec Reference** | Section 3: "действительно ли тесты проверяют поведение, а не только повторяют реализацию формул" |
| **Problem** | Many tests compute expected values using the **same formula** as the implementation (e.g., `0.05 * 0.55` instead of `0.0275`). This verifies the code does what the code does, not that it matches independent expectations. |
| **Consequence** | If formula is wrong in implementation, test passes anyway because it mirrors the bug. |
| **Test Coverage** | Some tests use hardcoded expected values (e.g., `test_optimistic_initial_intensity` line 329: `0.219 * 0.40`), but most repeat the formula. |

---

### 🟢 LOW: Missing Test for Monthly Override with Marketing Effectiveness

| Field | Value |
|-------|-------|
| **File** | `tests/test_scenarios_factors.py` |
| **Spec Reference** | Section A: "Проверить корректность квартальных значений и месячных overrides" + Section B |
| **Problem** | Tests verify monthly overrides for market demand (`test_monthly_override_used`) but not for marketing effectiveness. With custom matrix, monthly overrides should affect marketing effectiveness too. |
| **Consequence** | Gap in coverage for marketing effectiveness path with monthly overrides. |
| **Test Coverage** | No test covering monthly override → marketing effectiveness calculation. |

---

## Specification Compliance Matrix

| Spec Section | Requirement | Status | Notes |
|-------------|-------------|--------|-------|
| **A. Macro Impact Matrix** | Military: +0.8 pp/score | ✅ | `config.py:26` |
| | Tax Policy: +0.5 pp/score | ✅ | `config.py:27` |
| | Economic Recovery: +0.8 pp/score | ✅ | `config.py:28` |
| | Marketing Effectiveness initial = 0 | ✅ | `config.py:26-28` |
| | Matrix editable | ✅ | `TestMatrixIsolation` |
| | Market Demand clipped to ±10% | ✅ | `factors.py:130-131` |
| | Quarterly values correct | ✅ | `test_calculate_market_demand_impact` |
| | Monthly overrides work | ✅ | `test_get_factor_score_monthly_override` |
| **B. Market Demand & Marketing Effectiveness** | Market Demand from matrix or override | ✅ | `config.py:343-354` |
| | Marketing Effectiveness independent per scenario | ✅ | Separate override field |
| | No conflict with matrix | ⚠️ | Template hardcodes 0.0 override |
| | Default Marketing Effectiveness = 0.0 | ✅ | But see Medium issue above |
| | Signs, units, %→decimal correct | ✅ | `/ 100.0` conversion |
| **C. Sensitivity & Interaction** | Formula: D×SD + M×SM + K×D×M | ✅ | `adjustments.py:136-138` |
| | SD range 0.2–0.9 | ✅ | `config.py:32` |
| | SM range 0.1–0.5 | ✅ | `config.py:33` |
| | K range 0.1–0.5 | ✅ | `config.py:34` |
| | Optimistic: 0.80, 0.45, 0.40 | ✅ | `config.py:385-387` |
| | Base: 0.55, 0.30, 0.25 | ✅ | `config.py:406-408` |
| | Pessimistic: 0.20, 0.10, 0.10 | ✅ | `config.py:427-429` |
| **D. Promotional Activity** | Budget dev: +15%, 0%, -15% | ✅ | Templates |
| | Intensity levels: -5, -3, 0, +3, +5 | ✅ | `config.py:18` |
| | IntensityRatio = 1 + α×I, α=0.02 | ✅ | `config.py:270`, `adjustments.py:184` |
| | PromoIndex = BudgetRatio × IntensityRatio | ✅ | `adjustments.py:185` |
| | PromoEffect = (Index-1) × Sensitivity | ✅ | `adjustments.py:193` |
| | Promo Sensitivity: 0.40, 0.25, 0.10 | ✅ | Templates |
| | Zero/negative baseline handling | ❌ | **HIGH - Not implemented** |
| | No double-counting base budget | ✅ | Deviation from 1.0 |
| | Neutral baseline → PromoEffect = 0 | ✅ | `test_neutral_baseline_produces_zero` |
| **E. Total Adjustment** | Total = DemandMarketing + Promo | ✅ | `adjustments.py:251` |
| | Final = clip(Total, -0.20, +0.20) | ✅ | `adjustments.py:254-262` |
| | Cap applied after combining | ✅ | Verified in `test_cap_applied_after_combining` |
| | Decomposition correct | ✅ | Verified in multiple tests |

---

## Code Quality Assessment

### Strengths
1. **Clean architecture**: Clear separation of config (data), factors (macro calc), adjustments (business logic)
2. **Comprehensive validation**: NaN, infinity, boolean rejection, range checks on all inputs
3. **Immutability**: All dataclasses `frozen=True` with proper deep-copy isolation
4. **Traceability**: Result objects carry full breakdown (quarter, month, component contributions)
5. **Type hints**: Full typing throughout

### Areas for Improvement
1. **Zero/negative baseline budget**: Critical spec gap (High issue)
2. **Template marketing effectiveness override**: Design inconsistency (Medium)
3. **Runtime decomposition assert**: Commented out (Low)
4. **Test independence**: Many tests mirror implementation formulas (Low)

---

## Questions Requiring Clarification

| # | Question | Context |
|---|----------|---------|
| 1 | **What is the expected behavior when baseline budget ≤ 0?** | Spec says "correct handling" but doesn't define it. Should PromoEffect be 0? Should it use absolute budget? Should it raise? |
| 2 | **Should scenario templates use `None` or `0.0` for `marketing_effectiveness_override`?** | Spec says "default = 0.0" but also "set independently per scenario". Using `None` would allow custom matrix to work; using `0.0` forces the default. |
| 3 | **Is the budget deviation range (-100% to +100%) intentional or should it match scenario values (±15%)?** | Validation allows wider range than initial scenarios use. |
| 4 | **Should the PromoEffect decomposition be enforced at runtime (assert) or only in tests?** | Currently commented out in production code. |
| 5 | **Are monthly overrides expected to work for Marketing Effectiveness with custom matrix?** | Tests only cover market demand path. |

---

## Final Verdict

**PASS WITH MINOR ISSUES**

The implementation correctly implements the mathematical specification for macro impact, demand-marketing interaction, promotional effects, and total adjustment with capping. Validation is thorough, immutability is properly enforced, and the architecture is clean.

**Blocking issue for production**: The missing zero/negative baseline budget handling (High) should be resolved before use with real data, as synthetic marketing budgets could theoretically be zero or negative.

**Recommended fixes** (in priority order):
1. Implement zero/negative baseline budget handling per clarified requirements
2. Decide on template `marketing_effectiveness_override` strategy (None vs 0.0) and align
3. Consider narrowing budget deviation validation range or adding semantic warnings
4. Uncomment decomposition assert or add runtime validation
5. Add test for monthly override → marketing effectiveness path
6. Improve test independence by using hardcoded expected values

---

*Report generated by independent audit. No files were modified.*