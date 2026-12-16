# Revenue Forecasting for a $20M Manufacturer

**Languages / Мови:** [English](#english) | [Українська](#українська)

<a id="english"></a>

A complete, reproducible machine learning portfolio project demonstrating end-to-end **annual revenue forecasting** for a synthetic $20M manufacturing business using Python and scikit-learn.

> **Important**: This is a **portfolio demonstration project**. All data is **synthetic** and generated from code. No real client data is used. The business scenario, parameters, and generated values are entirely artificial. The project forecasts **aggregate monthly revenue** — it does **not** perform SKU-level demand forecasting.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Synthetic Business Scenario](#synthetic-business-scenario)
3. [Data Generation Methodology](#data-generation-methodology)
4. [Model Architecture](#model-architecture)
5. [Scenario Forecasting](#scenario-forecasting)
6. [Six Business Outputs](#six-business-outputs)
7. [Validation & Testing](#validation--testing)
8. [Reproducibility](#reproducibility)
9. [Project Structure](#project-structure)
10. [Quick Start](#quick-start)
11. [Development Commands](#development-commands)
12. [Key Technical Decisions](#key-technical-decisions)
13. [Methodological Transparency](#methodological-transparency)
14. [Technical Documentation](#technical-documentation)
15. [LinkedIn Publication Series](#linkedin-publication-series)
16. [Attribution](#attribution)
17. [License](#license)

---

## Project Overview

This project builds an aggregate monthly revenue forecasting pipeline for a **synthetic** $20M manufacturing business. It uses **94 historical monthly observations** (January 2019 – October 2026) and generates a **14-month forecast** (November 2026 – December 2027). It demonstrates production-oriented ML practices including:

- **Synthetic data generation** with realistic patterns: piecewise trend (4 phases), explicit zero-sum seasonality, Ukrainian calendar (pre-war/wartime), ROAS-based marketing, natural outliers (~2% at 3σ dynamic)
- **Data preprocessing** handling duplicates, missing values, and outliers
- **Exploratory Data Analysis** with comprehensive visualizations
- **Feature engineering** including YoY changes, marketing budget, promotion calendar, and working days
- **Horizon-specific model selection**: candidates are ranked independently by Validation MAE at 1, 3, and 12 months; the 12-month winner drives the coherent 14-month annual-planning forecast
- **Time-series validation** using expanding-window walk-forward backtesting with non-overlapping forecast blocks (`step = horizon`)
- **14-month recursive forecasting** (November 2026 – December 2027)
- **Macro-adjusted scenario analysis** with 3 factors × 2 outputs, quarterly tuple keys, monthly overrides with precedence, ±20% cap
- **Conformal prediction**: declared in configuration (`ForecastConfig.conformal_alpha=0.1`) but **NOT implemented** in `forecasting/predict.py`

### Key Metrics

| Metric | Value |
|--------|-------|
| Historical months | 94 (Jan 2019 – Oct 2026) |
| Forecast months | 14 (Nov 2026 – Dec 2027) |
| Total generated months | 108 |
| GB model: n_estimators | 300 |
| GB model: max_depth | 4 |
| GB model: learning_rate | 0.05 |
| GB model: subsample | 0.8 |
| Test suite | 426 tests, all passing (latest full run, 2026-12-08) |
| Code coverage | 92% overall (scenarios: 93–100%) |

---

## Synthetic Business Scenario

A hypothetical manufacturer with approximately **$20 million in annual sales (≈$1.67M/month average)**. The synthetic data represents monthly aggregate revenue influenced by:

- **Piecewise trend (4 phases)**: Growth (2019–2022) → Decline/War (2022–2024) → Recovery (2024–2026) → Forecast (2026–2027)
- **Explicit 12-month seasonal profile**: zero-sum, non-sinusoidal, calibrated to Ukrainian market patterns
- **Promotional campaigns**: deterministic calendar, 15% multiplicative lift on trend
- **Marketing budget**: piecewise trajectory with ROAS=2.0, deterministic with no noise
- **Working days**: Ukrainian calendar with pre-war (holidays excluded) vs wartime (holidays = working days) regimes
- **Noise**: dynamic σ per month, ~2% natural outliers at 3σ (separate from artificial quality defects)

---

## Data Generation Methodology

### Period & Observations

| Parameter | Value |
|-----------|-------|
| Historical period | January 2019 – October 2026 |
| Forecast period | November 2026 – December 2027 |
| Frequency | Monthly (month-start, `MS` frequency) |
| Total observations | 108 monthly records |
| Reference date (t=0) | January 2022 |

### Additive Model (6 Components)

```
total_revenue = trend + seasonal + promo_effect + marketing_effect + working_day_effect + noise
```

| Component | Implementation | Key Parameters |
|-----------|---------------|----------------|
| **Trend** | Piecewise linear, 4 phases, continuity enforced at boundaries | Phase 1: +5,000/mo (2019-01 → 2022-01)<br>Phase 2: -17,500/mo (2022-02 → 2024-09)<br>Phase 3: +16,000/mo (2024-10 → 2026-10)<br>Phase 4: +5,000/mo (2026-11 → 2027-12) |
| **Seasonality** | Explicit 12-month profile, zero-sum, annual repeat verified | Not sinusoidal; 12 explicit monthly factors |
| **Promotions** | Deterministic calendar, 15% lift on trend | Fixed months (Mar, Jun, Sep, Nov); no timing variation |
| **Marketing** | Piecewise budget trajectory, ROAS-based effect | Effect = budget × efficiency (deterministic) |
| **Working Days** | Ukrainian calendar with regime switch | Pre-war (≤2022-02): holidays excluded<br>Wartime (≥2022-03): holidays = working days |
| **Noise** | Normal(0, σ_dynamic), ~2% natural outliers at 3σ | σ varies by month; outliers flagged in `is_natural_outlier` |

### Artificial Data Quality Issues (Optional, Separate Dataset)

A separate "dirty" dataset can be generated with controlled issues (seed = 43, distinct from generation seed 42):

1. **2 duplicate rows** (exact copies of random existing rows)
2. **3 missing `marketing_budget` values** (set to `NaN` at random indices)
3. **1 revenue anomaly** (±$150,000 added to original value at random index)

> The clean dataset is **always preserved unchanged**. Quality issues are only added to a copy when explicitly requested. The artificial anomaly is **distinct from natural outliers** (which are generated at seed 142 = 42 + 100 as part of the stochastic process).

---

## Model Architecture

### Horizon-Specific Model Selection

The project compares four candidates independently for each forecast horizon:

- `NaiveForecaster` — last observed value
- `SeasonalNaiveForecaster` — same month previous year
- `RidgeForecaster` — Ridge regression with time-series cross-validation
- `GBForecaster` — Gradient Boosting Regressor (300 estimators, max_depth=4, learning_rate=0.05)

**Selection rule:** choose the candidate with the lowest Validation MAE for the matching horizon. Final Test is never used for selection.

- 1-month model → standalone operational forecast
- 3-month model → standalone quarterly forecast
- 12-month model → primary annual-planning model and the single coherent 14-month recursive forecast path
- The 1m and 3m forecasts are separate products; they are not stitched into the annual path.
- Validation uses non-overlapping windows (`step = horizon`). The number of 12-month windows is small, so the annual winner must be reported with its window count and interpreted cautiously.

Phase 5 is now integrated with the same horizon-specific selection protocol. The notebook reproduces the current Phase 4 configuration (82 Development months, 48-month initial training window, non-overlapping 1m/3m/12m validation windows), then refits the 12m Validation MAE winner on all 94 historical months for its coherent 14-month scenario path. In the current run, Gradient Boosting wins 1m (34 windows) and 3m (11 windows), while Naive wins 12m (2 windows); the small 12m window count means confidence remains limited.

### Feature Engineering (34 Features)

- Lag features (1, 2, 3, 6, 12 months)
- Rolling statistics (3, 6, 12-month windows)
- Year-over-year changes
- Month-of-year, quarter, season indicators
- Promotion flags and marketing budget
- Working days and holiday indicators
- Trend and seasonality decomposition residuals

---

## Scenario Forecasting

### Architecture Highlights

| Feature | Implementation |
|---------|----------------|
| **Recursive forecasting** | One shared unadjusted Model Reference path, calculated once for all scenarios |
| **Selected-Model Reference** | Single recursive run of the 12m-selected model with no scenario adjustments |
| **Base scenario = Selected-Model Reference** | Verified: max difference < 1e-10 (actual: 0.00e+00) |
| **Model-aware recursion** | One-step predict_recursive() calls advance only the unadjusted reference history; scenario adjustments never feed into later model predictions |
| **Quarterly keys** | Tuple `(year, quarter)` — enables Q4 2026 ≠ Q4 2027 independence |
| **Monthly overrides** | `YYYY-MM` keys take precedence over quarterly scores |
| **Impact matrix** | 3 factors × 2 outputs (Market Demand, Marketing Effectiveness) |
| **Cap enforcement** | ±20% on total adjustment per month |

**Independent Adjustment semantics:** For scenario `s` and month `t`, `Forecast[s,t] = ModelReference[t] × (1 + Adjustment[s,t])`. The model history advances with the unadjusted reference prediction; adjusted scenario revenue is output-only and is never fed into the next month. Scenario effects therefore do not compound over time.

### Macro Factors (3) → Outputs (2)

| Factor | Market Demand | Marketing Effectiveness |
|--------|---------------|------------------------|
| Military Situation | **+0.8** | **0.0** |
| Tax Policy | **+0.5** | **0.0** |
| Economic Recovery Funding | **+0.8** | **0.0** |

> **Note**: Marketing Effectiveness coefficients are **all zeros** in the approved impact matrix. The `marketing_effectiveness` output is driven solely by manual overrides in scenario configs (Optimistic: +0.03, Pessimistic: -0.03).

**How to interpret editable macro settings:** A coefficient defines the strength of a factor's impact; the factor score defines the direction and intensity of the assumption. Changing a coefficient alone does not affect the forecast when the corresponding macro-factor score is zero. To activate an assumption, set both the coefficient and a non-zero factor score.

The editable settings are in **Cell 6** of the [scenario forecasting notebook](notebooks/04_forecasting_scenarios.ipynb#user-editable-parameter-block-cell-6).

### Sensitivity Configuration (Shared Across All 3 Scenarios)

| Parameter | Value | Note |
|-----------|-------|------|
| `demand_sensitivity` | 0.55 | Shared — **not scenario-specific** |
| `marketing_sensitivity` | 0.30 | Shared — **not scenario-specific** |
| `interaction_k` | 0.25 | Shared — **not scenario-specific** |
| `promo_sensitivity` | 0.25 | Shared — **not scenario-specific** |

> **Discrepancy from original specification**: The initial design specified scenario-specific sensitivity values (Optimistic: 0.80/0.45/0.40/0.40, Base: 0.55/0.30/0.25/0.25, Pessimistic: 0.20/0.10/0.10/0.10). The executable notebook pipeline creates **one shared `SensitivityConfig`** (demand_sensitivity=0.55, marketing_sensitivity=0.30, interaction_k=0.25, promo_sensitivity=0.25) and passes it to all three scenarios. The scenario-specific factory functions in `config.py` (`create_optimistic_scenario`, etc.) exist but are **not called** by the current notebook pipeline; their values are not active settings.

### Scenario Definitions

| Parameter | Optimistic | Base | Pessimistic |
|-----------|------------|------|-------------|
| Promo budget deviation | +15% | 0% | -15% |
| Promo intensity | 3 | 0 | -3 |
| Market demand override | +0.05 | None | -0.05 |
| Marketing effectiveness override | +0.03 | 0.0 | -0.03 |
| Macro quarterly scores | User-defined (default: {}) | User-defined (default: {}) | User-defined (default: {}) |

---

## Six Business Outputs

The `04_forecasting_scenarios.ipynb` notebook produces six business-ready outputs:

| # | Output | Format | Description |
|---|--------|--------|-------------|
| **1** | **Monthly Forecast Table** | `pd.DataFrame` 14×4 | Index="YYYY-MM", columns=[Selected-Model Reference, Optimistic, Base, Pessimistic] |
| **2** | **Quarterly & Annual Comparisons** | Two `pd.DataFrame`s | Quarterly: 5 rows (Q4 2026 partial + Q1–Q4 2027)<br>Annual: 2 rows (2026 Nov–Dec, 2027 full) |
| **3** | **Historical + Forecast Chart** | Matplotlib Figure | Actual `total_revenue` (94 historical months) + 3 forecast lines: Model Reference / Base, Optimistic, and Pessimistic (14 forecast months) |
| **4** | **Scenario Comparison Chart** | Matplotlib Figure | 3 lines over the 14-month horizon: Model Reference / Base, Optimistic, and Pessimistic |
| **5** | **Factor Contribution Tables** | `dict[str, pd.DataFrame]` | Per-scenario monthly decomposition: demand, marketing, interaction, promo budget, promo intensity, macro market demand, macro marketing effectiveness |
| **6** | **Dynamic Business Interpretation** | Markdown | Auto-generated text: key drivers, cap bindings, scenario deltas, Q4 2026 vs 2027 independence note |

All tables use `display(df)` for rich Jupyter rendering. Verification cell asserts Base/selected-model equivalence `< 1e-10`.

---

## Validation & Testing

### Test Suite

- **426 tests collected and passing** in the latest full test run (exit code 0; 2026-12-08)
- Coverage: **92% overall**. The suite covers walk-forward validation, baselines, feature engineering, data generation, EDA, forecasting, model implementations, and scenario logic.


### Key Invariants Verified

| Invariant | Test | Status |
|-----------|------|--------|
| Base scenario = Selected-Model Reference (< 1e-10) | `TestBaseEquivalenceToModelReference` | ✅ 0.00e+00 |
| Q4 2026 and Q4 2027 independent | `TestQ4YearQuarterIndependence` | ✅ |
| Cap enforcement ±20% | `TestMonthByMonthAdjustmentApplication` | ✅ |
| Shared unadjusted model-reference path | `test_all_scenarios_reuse_one_model_reference_path` | ✅ |
| Independent monthly scenario adjustments | `TestScenarioOutputIndependence` | ✅ |
| Monthly override precedence | `TestCalculateMacroImpact` | ✅ |
| Promo decomposition exact | `TestCalculatePromoEffect` | ✅ |
| -100% budget deviation allowed | `TestMinus100PercentBudget` | ✅ |

### Validation Methodology

- **Expanding-window walk-forward validation** with non-overlapping forecast blocks (`step = horizon`)
- Metrics: MAE, RMSE, WAPE, MASE
- Conformal prediction: **declared in config, NOT implemented**

---

## Reproducibility

| Element | Value |
|---------|-------|
| Python version | 3.13.7 (pinned in `.python-version`) |
| Package manager | uv (locked in `uv.lock`) |
| Data generation seed | **42** (trend noise, seasonality, marketing); **142** (natural outliers: `cfg.random_seed + 100`) |
| Quality issues seed | **43** (artificial defects: duplicates, missing values, anomaly — separate from generation) |
| Model random_state | 42 (GBRegressor, Ridge CV, train/test splits) |
| Dependencies | Exact versions locked in `uv.lock` |

> **Seed separation**: The main data generator uses seed 42 for trend noise, seasonality, and marketing. Natural outlier injection uses seed 142 (cfg.random_seed + 100). Artificial quality defects use seed 43 on a **copy** of the clean data. The clean dataset is never modified.

---

## Project Structure

```
revenue-forecasting-ml/
├── data/
│   ├── raw/                 # Generated synthetic data (gitignored)
│   └── processed/           # Cleaned features (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb                    # Exploratory Data Analysis
│   ├── 02_modeling.ipynb               # Model training and comparison
│   ├── 04_forecasting_scenarios.ipynb  # Phase 5.4 — 6 business outputs (MAIN)
│   └── 04_forecasting_scenarios_executed.ipynb  # Pre-executed with outputs
├── src/
│   └── demand_forecast/
│       ├── __init__.py
│       ├── config.py                 # Dataclass configurations
│       ├── data/
│       │   ├── __init__.py
│       │   ├── generate.py           # Synthetic data generation (Phase 2)
│       │   └── features.py           # Feature engineering
│       ├── eda/                      # 7 modules (Phase 3)
│       ├── models/
│       │   ├── __init__.py
│       │   ├── baselines.py          # Naive, SeasonalNaive candidate models
│       │   ├── ridge.py              # RidgeForecaster candidate model
│       │   └── gb.py                 # GBForecaster candidate model
│       ├── validation/
│       │   ├── __init__.py
│       │   └── backtest.py           # Expanding-window walk-forward validation
│       ├── forecasting/
│       │   ├── __init__.py
│       │   └── predict.py            # Final forecast (conformal declared, not implemented)
│       └── scenarios/                # Phase 5 — портфоліо-демо (production-oriented практики, не розгорнута система)
│           ├── __init__.py
│           ├── config.py             # ScenarioConfig, MacroConfig, etc.
│           ├── factors.py            # Macro factor calculations
│           ├── adjustments.py        # Demand/marketing/promo effects
│           └── forecast.py           # Recursive forecasting
├── tests/                            # Test suite
│   ├── test_backtest.py
│   ├── test_baselines.py
│   ├── test_data_generation.py
│   ├── test_eda.py
│   ├── test_features.py
│   ├── test_forecasting_predict.py
│   ├── test_models.py
│   ├── test_scenarios_adjustments.py
│   ├── test_scenarios_config.py
│   ├── test_scenarios_factors.py
│   └── test_scenarios_forecast.py
├── reports/figures/                  # Generated plots (gitignored)
├── docs/technical/                   # Audits, design plans, implementation history
│   ├── README.md                     # Documentation index
│   ├── audits/                       # Historical audits and action plan
│   └── plans/                        # Phase 5.4 design plans
├── .github/workflows/ci.yml          # Lint + test + typecheck
├── pyproject.toml                    # Project config, dependencies, tooling
├── uv.lock                           # Locked dependencies
├── run_pipeline.py                   # SKELETON ONLY (TODO comments, not a working CLI)
├── Makefile                          # Common commands
└── README.md                         # This file
```

> **Note**: `run_pipeline.py` is a **skeleton with TODO comments** — not a working CLI entry point. Expanding window validation is implemented in `02_modeling.ipynb` and `src/demand_forecast/validation/backtest.py`; there is no separate `03_backtesting.ipynb` file.

---

## Quick Start

### Prerequisites

- Python 3.13+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip

### Installation

```bash
# Clone and enter the project
git clone https://github.com/user-copilot/revenue-forecasting-ml.git
cd revenue-forecasting-ml

# Create virtual environment and install dependencies
uv sync --all-extras

# Or with pip:
# python -m venv .venv
# source .venv/bin/activate
# pip install -e ".[dev]"

# Register Jupyter kernel
uv run python -m ipykernel install --user --name=demand-forecast --display-name="Demand Forecast"
```

### Run Notebooks

```bash
# Open Jupyter Lab
uv run jupyter lab
```

Key notebook: **`notebooks/04_forecasting_scenarios.ipynb`** — executes the full Phase 5.4 pipeline and produces all 6 business outputs.

### Generate Synthetic Data

```bash
# Generate clean data only
uv run python -m demand_forecast.data.generate

# Generate both clean and dirty datasets
uv run python -c "
from demand_forecast.data.generate import generate_and_save_data
from demand_forecast.config import config
from pathlib import Path
generate_and_save_data(Path(config.paths.data_raw), include_quality_issues=True)
"
```

---

## Development Commands

```bash
# Run all tests
uv run pytest

# Run tests with coverage
uv run pytest --cov=src/demand_forecast

# Run lint and formatting checks (same scope as CI)
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/

# Run type checking (all 27 source files)
uv run mypy src/demand_forecast

# Run specific test modules
uv run pytest tests/test_forecasting_predict.py -v
uv run pytest tests/test_scenarios_forecast.py -v
uv run pytest tests/test_data_generation.py -v
```

---

## Key Technical Decisions

| Aspect | Choice | Rationale |
|--------|--------|-----------|
| Python | 3.13.7 | Modern, pinned for reproducibility |
| Package manager | uv | Fast, reliable locking via `uv.lock` |
| ML library | scikit-learn (built-in GBR) | No external ML deps; transparent, auditable |
| Model selection | Horizon-specific Validation MAE | Each forecast horizon selects its own winner; 12m is the annual-planning priority |
| GB hyperparameters | 300 / 4 / 0.05 / 0.8 | Balanced bias-variance; verified on synthetic data |
| Validation | Expanding window | Appropriate for single-series forecasting |
| Uncertainty quantification | Conformal prediction (config only) | Declared in `ForecastConfig`; NOT implemented |
| Configuration | Python dataclasses (frozen) | Type-safe, IDE-friendly, validated in `__post_init__` |
| Scenario architecture | One shared recursive reference + independent monthly adjustments | Prevents scenario effects from compounding across months |
| Quarterly keys | Tuple `(year, quarter)` | Enables Q4 2026 ≠ Q4 2027 independence |
| Monthly override precedence | Explicit in `MacroConfig.get_factor_score()` | Business requirement: monthly precision over quarterly |
| Cap on adjustments | ±20% per month | Prevents runaway scenario divergence |

---

## Methodological Transparency

### What This Project IS

- A **portfolio demonstration** of production-oriented ML engineering practices
- A **synthetic end-to-end pipeline** with known ground truth for validation
- A **scenario analysis tool** for business decision support (what-if exploration)
- **Tested, type-checked, and linted** (426 tests passing; 92% overall coverage; Ruff and mypy checks pass)

### What This Project is NOT

- **Not SKU-level forecasting** — forecasts aggregate monthly revenue only
- **Not production-ready** — synthetic data, expert assumptions, no causal claims
- **Not a causal model** — macro factors are **expert-specified coefficients**, not estimated from data
- **Not a statistical confidence interval** — scenario range (Optimistic–Pessimistic) is a **planning envelope**, not a probabilistic prediction interval
- **Not conformal prediction** — declared in config, not implemented in code

### Explicit Assumptions

1. **Synthetic data**: All patterns (trend, seasonality, promo, marketing, calendar) are **expert-specified**, not learned from real data
2. **Additive decomposition**: Components sum linearly — no interactions in ground truth
3. **Macro impact matrix**: Coefficients are **subjective expert inputs** (e.g., Military Situation → Market Demand = +0.8)
4. **Marketing effectiveness = 0** in impact matrix; driven only by manual scenario overrides
5. **Sensitivity parameters**: Shared across scenarios (implementation) vs scenario-specific (original spec) — documented discrepancy
6. **Natural outliers**: ~2% at 3σ dynamic — exact count not verified (depends on random draw at seed 42; test validates range 0–5)
7. **No retraining**: Model trained once on 94-month historical; 14-month forecast uses recursive features only

---

## Technical Documentation

The project includes a structured [technical documentation archive](docs/technical/README.md) with historical audits, Phase 5.4 design plans, and a chronological record of implementation decisions and verification. Historical reports are clearly marked and should not be read as the current project status.

---

## LinkedIn Publication Series

The project is also presented in a five-part bilingual [LinkedIn publication series](linkedin_publication/README_publication.txt): five English posts and five Ukrainian posts. The archive preserves the published texts and their visuals.

---

## Attribution

| Role | Agent |
|------|-------|
| **Project Owner** | Igor DS |
| **Coordinator / Architect** | ChatGPT |
| **Primary Executor** | Claude Code CLI |
| **Reserve Reviewer** | Codex CLI |

No fictional author names are used.

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

---

<a id="українська"></a>

# Прогнозування виручки виробника на річному горизонті ($20M)

Повний, відтворюваний портфоліо-проект машинного навчання, що демонструє комплексне **прогнозування виручки виробника на річному горизонті** для синтетичного виробничого бізнесу на $20M з використанням Python та scikit-learn.

> **Важливо**: Це **портфоліо-демонстраційний проєкт**. Усі дані **синтетичні** і згенеровані кодом. Жодних реальних клієнтських даних не використовується. Бізнес-сценарій, параметри та згенеровані значення повністю штучні. Проєкт прогнозує **сукупну місячну виручку** — він **НЕ** виконує SKU-level прогнозування попиту.

---

## Зміст

1. [Огляд проєкту](#огляд-проєкту)
2. [Синтетичний бізнес-сценарій](#синтетичний-бізнес-сценарій)
3. [Методологія генерації даних](#методологія-генерації-даних)
4. [Архітектура моделі](#архітектура-моделі)
5. [Сценарне прогнозування](#сценарне-прогнозування)
6. [Шість бізнес-виводів](#шість-бізнес-виводів)
7. [Валідація та тестування](#валідація-та-тестування)
8. [Відтворюваність](#відтворюваність)
9. [Структура проєкту](#структура-проєкту)
10. [Швидкий старт](#швидкий-старт)
11. [Команди розробки](#команди-розробки)
12. [Ключові технічні рішення](#ключові-технічні-рішення)
13. [Методологічна прозорість](#методологічна-прозорість)
14. [Технічна документація](#технічна-документація)
15. [Серія публікацій у LinkedIn](#серія-публікацій-у-linkedin)
16. [Авторство](#авторство)
17. [Ліцензія](#ліцензія-1)

---

## Огляд проєкту

Цей проєкт будує конвеєр прогнозування **сукупної місячної виручки** для **синтетичного** виробничого бізнесу на $20M. Він використовує **94 історичні місячні спостереження** (січень 2019 – жовтень 2026) і формує **14-місячний прогноз** (листопад 2026 – грудень 2027). Проєкт демонструє практики ML, орієнтовані на продакшн:

- **Генерація синтетичних даних** з реалістичними патернами: кусково-лінійний тренд (4 фази), експліцитна zero-sum сезонність, український календар (передвоєнний/воєнний час), ROAS-базовий маркетинг, природні викиди (~2% за 3σ динамічно)
- **Попередня обробка даних** з обробкою дублікатів, пропущених значень та викидів
- **Розвідувальний аналіз даних (EDA)** з комплексними візуалізаціями
- **Інжиніринг ознак**, зокрема розрахунок річних змін (YoY), маркетинговий бюджет, промо-календар та робочі дні
- **Вибір моделі окремо для кожного горизонту**: кандидати порівнюються за Validation MAE на 1, 3 та 12 місяців; переможець 12-місячного горизонту формує єдиний 14-місячний прогноз для річного планування
- **Валідація часових рядів** методом walk-forward з розширюваним навчальним вікном та неперекривними блоками прогнозу (`step = horizon`)
- **14-місячне рекурсивне прогнозування** (листопад 2026 – грудень 2027)
- **Макро-скоррегований сценарний аналіз** з 3 факторами × 2 виходами, quarterly tuple keys, місячними оверрайдами з пріоритетом, ±20% cap
- **Conformal prediction**: оголошений у конфігурації (`ForecastConfig.conformal_alpha=0.1`) але **НЕ реалізований** у `forecasting/predict.py`

### Ключові метрики

| Метрика | Значення |
|---------|----------|
| Історичні місяці | 94 (січ 2019 – жовт 2026) |
| Прогнозні місяці | 14 (лист 2026 – груд 2027) |
| Всього згенеровано місяців | 108 |
| GB модель: n_estimators | 300 |
| GB модель: max_depth | 4 |
| GB модель: learning_rate | 0.05 |
| GB модель: subsample | 0.8 |
| Тестовий набір | 426 тестів, усі пройдені (повний запуск 2026-12-08) |
| Покриття коду | 92% загалом (scenarios: 93–100%) |

---

## Синтетичний бізнес-сценарій

Гіпотетичний виробник із приблизно **$20 млн річної виручки (≈$1.67M/місяць середньо)**. Синтетичні дані представляють місячну сукупну виручку, що формується під впливом:

- **Кусково-лінійний тренд (4 фази)**: Зростання (2019–2022) → Спад/Війна (2022–2024) → Відновлення (2024–2026) → Прогноз (2026–2027)
- **Експліцитний 12-місячний сезонний профіль**: zero-sum, несинусоїдальний, калібрований під українські ринкові патерни
- **Промо-кампанії**: детермінований календар, 15% мультиплікативний підйом на тренді
- **Маркетинговий бюджет**: кусково-лінійна траєкторія з ROAS=2.0, детермінована без шуму
- **Робочі дні**: український календар з перемиканням режимів: передвоєнний (святкові дні виключені) vs воєнний час (святкові = робочі дні)
- **Шум**: динамічне σ на місяць, ~2% природних викидів за 3σ (окремо від штучних дефектів якості)

---

## Методологія генерації даних

### Період та спостереження

| Параметр | Значення |
|----------|----------|
| Історичний період | Січень 2019 – Жовтень 2026 |
| Прогнозний період | Листопад 2026 – Грудень 2027 |
| Частота | Місячна (month-start, `MS` frequency) |
| Всього спостережень | 108 місячних записів |
| Референс дата (t=0) | Січень 2022 |

### Адитивна модель (6 компонентів)

```
total_revenue = trend + seasonal + promo_effect + marketing_effect + working_day_effect + noise
```

| Компонент | Реалізація | Ключові параметри |
|-----------|------------|-------------------|
| **Тренд** | Piecewise linear, 4 фази, неперервність на границях | Фаза 1: +5,000/міс (2019-01 → 2022-01)<br>Фаза 2: -17,500/міс (2022-02 → 2024-09)<br>Фаза 3: +16,000/міс (2024-10 → 2026-10)<br>Фаза 4: +5,000/міс (2026-11 → 2027-12) |
| **Сезонність** | Експліцитний 12-місячний профіль, zero-sum, перевірена річна повторюваність | Не синусоїда; 12 експліцитних місячних факторів |
| **Промо** | Детермінований календар, 15% lift на тренді | Фіксовані місяці (Бер, Чер, Вер, Лис); без варіації таймінгу |
| **Маркетинг** | Piecewise траєкторія бюджету, ROAS-базовий ефект | Ефект = budget × efficiency (детерміновано) |
| **Робочі дні** | Український календар з перемиканням режимів | Передвоєнний (≤2022-02): святкові дні не враховуються<br>Воєнний час (≥2022-03): святкові дні є робочими |
| **Шум** | Normal(0, σ_dynamic), ~2% природних викидів за 3σ | σ змінюється по місяцях; викиди позначені в `is_natural_outlier` |

### Штучні дефекти якості даних (Опціонально, Окремий датасет)

Може бути згенерований окремий "брудний" датасет з контрольованими проблемами (seed = 43, відмінний від генерації seed 42):

1. **2 дубльовані рядки** (точні копії випадкових існуючих рядків)
2. **3 пропущені значення `marketing_budget`** (встановлені в `NaN` у випадкових індексах)
3. **1 аномалія виручки** (±$150,000 додано до оригінального значення у випадковому індексі)

> Чистий датасет **завжди зберігається незмінним**. Проблеми якості додаються лише до копії при явному запиті. Штучна аномалія **окремо від природних викидів** (які генеруються за seed 42 як частина стохастичного процесу).

---

## Архітектура моделі

### Вибір моделі окремо для кожного горизонту

Проєкт незалежно порівнює чотири моделі-кандидати для кожного прогнозного горизонту:

- `NaiveForecaster` — останнє спостережене значення
- `SeasonalNaiveForecaster` — той самий місяць минулого року
- `RidgeForecaster` — Ridge-регресія з часовою крос-валідацією
- `GBForecaster` — Gradient Boosting Regressor (300 естіматорів, max_depth=4, learning_rate=0.05)

**Правило вибору:** перемагає модель із найменшою Validation MAE для відповідного горизонту. Final Test ніколи не використовується для вибору.

- Модель 1m → окремий оперативний прогноз
- Модель 3m → окремий квартальний прогноз
- Модель 12m → основна модель річного планування та єдина узгоджена рекурсивна траєкторія на 14 місяців
- Прогнози 1m і 3m є окремими продуктами; вони не склеюються з річною траєкторією.
- Валідація використовує неперекривні вікна (`step = horizon`). Кількість 12-місячних вікон невелика, тому переможця річного горизонту потрібно показувати разом із кількістю вікон і трактувати обережно.

Phase 5 тепер інтегровано з тією самою методологією вибору моделі за горизонтами. Ноутбук повторює поточну конфігурацію Phase 4 (82 місяці Development, початкове навчальне вікно 48 місяців, неперекривні вікна валідації 1m/3m/12m), а потім перенавчає переможця Validation MAE на 12m на всіх 94 історичних місяцях для єдиної 14-місячної сценарної траєкторії. У поточному запуску Gradient Boosting перемагає на 1m (34 вікна) і 3m (11 вікон), а Naive — на 12m (2 вікна); мала кількість 12m-вікон означає обмежену надійність оцінки.

### Інжиніринг ознак (34 ознаки)

- Lag features (1, 2, 3, 6, 12 місяців)
- Rolling статистики (3, 6, 12-місячні вікна)
- Річні зміни (Year-over-year)
- Індикатори місяця року, кварталу, сезону
- Промо-прапорці та маркетинговий бюджет
- Робочі дні та індикатори святкових днів
- Залишкові компоненти після декомпозиції тренду та сезонності

---

## Сценарне прогнозування

### Ключові архітектурні рішення

| Риса | Реалізація |
|------|------------|
| **Рекурсивне прогнозування** | Одна спільна нескоригована траєкторія Model Reference для всіх сценаріїв |
| **Selected-Model Reference** | Один рекурсивний прогін 12m-переможця без сценарних коригувань |
| **Base scene = Selected-Model Reference** | Перевірено: max різниця < 1e-10 (фактично: 0.00e+00) |
| **Model-aware recursion** | Однокрокові виклики predict_recursive() оновлюють лише нескориговану історію Reference; сценарні коригування не впливають на наступні прогнози моделі |
| **Quarterly ключі** | Tuple `(year, quarter)` — дозволяє Q4 2026 ≠ Q4 2027 незалежність |
| **Місячні оверрайди** | Ключі `YYYY-MM` мають пріоритет над quarterly scores |
| **Імпакт-матриця** | 3 фактори × 2 виходи (Market Demand, Marketing Effectiveness) |
| **Cap enforcement** | ±20% на загальну коректировку на місяць |

**Семантика Independent Adjustment:** Для сценарію `s` та місяця `t`: `Forecast[s,t] = ModelReference[t] × (1 + Adjustment[s,t])`. Історія моделі оновлюється нескоригованим прогнозом Reference; скоригована сценарна виручка є лише виходом і не потрапляє в історію наступного місяця. Тому сценарний ефект не накопичується з часом.

### Макро-фактори (3) → Виходи (2)

| Фактор | Market Demand | Marketing Effectiveness |
|--------|---------------|------------------------|
| Military Situation | **+0.8** | **0.0** |
| Tax Policy | **+0.5** | **0.0** |
| Economic Recovery Funding | **+0.8** | **0.0** |

> **Примітка**: Коефіцієнти Marketing Effectiveness — **всі нулі** у затвердженій impact matrix. Вихід `marketing_effectiveness` формується виключно ручними оверрайдами в конфігах сценаріїв (Optimistic: +0.03, Pessimistic: -0.03).

**Як інтерпретувати налаштування макрофакторів:** Коефіцієнт задає силу впливу фактора, а оцінка фактора — напрям і інтенсивність припущення. Зміна коефіцієнта сама по собі не впливає на прогноз, якщо відповідна оцінка макрофактора дорівнює нулю. Щоб активувати припущення, потрібно задати і коефіцієнт, і ненульову оцінку фактора.

Налаштування доступні у **Cell 6** [ноутбука сценарного прогнозування](notebooks/04_forecasting_scenarios.ipynb#user-editable-parameter-block-cell-6).

### Конфігурація чутливості (Shared Across All 3 Scenarios)

| Параметр | Значення | Примітка |
|----------|----------|----------|
| `demand_sensitivity` | 0.55 | Shared — **НЕ scene-specific** |
| `marketing_sensitivity` | 0.30 | Shared — **НЕ scene-specific** |
| `interaction_k` | 0.25 | Shared — **НЕ scene-specific** |
| `promo_sensitivity` | 0.25 | Shared — **НЕ scene-specific** |

> **Розбіжність з оригінальною специфікацією**: Початковий дизайн передбачав scene-specific sensitivity (Optimistic: 0.80/0.45/0.40/0.40, Base: 0.55/0.30/0.25/0.25, Pessimistic: 0.20/0.10/0.10/0.10). Виконуваний ноутбук створює **один спільний `SensitivityConfig`** (demand_sensitivity=0.55, marketing_sensitivity=0.30, interaction_k=0.25, promo_sensitivity=0.25) і передає його у всі три сценарії. Фабричні функції у `config.py` (`create_optimistic_scenario` тощо) існують, але **не викликаються** поточним конвеєром ноутбука; їх значення не є активними налаштуваннями.

### Визначення сценаріїв

| Параметр | Optimistic | Base | Pessimistic |
|----------|------------|------|-------------|
| Promo budget deviation | +15% | 0% | -15% |
| Promo intensity | 3 | 0 | -3 |
| Market demand override | +0.05 | None | -0.05 |
| Marketing effectiveness override | +0.03 | 0.0 | -0.03 |
| Macro quarterly scores | Користувач (дефолт: {}) | Користувач (дефолт: {}) | Користувач (дефолт: {}) |

---

## Шість бізнес-виводів

Ноутбук `04_forecasting_scenarios.ipynb` генерує шість бізнес-готовних виводів:

| # | Вивід | Формат | Опис |
|---|-------|--------|------|
| **1** | **Monthly Forecast Table** | `pd.DataFrame` 14×4 | Index="YYYY-MM", columns=[Selected-Model Reference, Optimistic, Base, Pessimistic] |
| **2** | **Quarterly & Annual Comparisons** | Два `pd.DataFrame` | Quarterly: 5 рядків (Q4 2026 partial + Q1–Q4 2027)<br>Annual: 2 рядки (2026 лис-груд, 2027 повний) |
| **3** | **Historical + Forecast Chart** | Matplotlib Figure | Actual `total_revenue` (94 історичні місяці) + 3 прогнозні лінії: Model Reference / Base, Optimistic і Pessimistic (14 прогнозних місяців) |
| **4** | **Scenario Comparison Chart** | Matplotlib Figure | 3 лінії на 14-місячному горизонті: Model Reference / Base, Optimistic і Pessimistic |
| **5** | **Factor Contribution Tables** | `dict[str, pd.DataFrame]` | Розбивка по сценарах/місяцях: demand, marketing, interaction, promo budget, promo intensity, macro market demand, macro marketing effectiveness |
| **6** | **Dynamic Business Interpretation** | Markdown | Автогенерований текст: ключові драйвери, спрацювання капів, дельти сценаріїв, нотатка про незалежність Q4 2026 vs 2027 |

Усі таблиці використовують `display(df)` для багатого Jupyter-рендерингу. Верифікаційна клітинка перевіряє Base/selected-model equivalence `< 1e-10`.

---

## Валідація та тестування

### Тестовий набір

- **426 тестів зібрано та успішно пройдено** в останньому повному запуску (exit code 0; 2026-12-08)
- Покриття коду: **92% загалом**. Тестовий набір охоплює walk-forward валідацію, baseline-моделі, інжиніринг ознак, генерацію даних, EDA, прогнозування, моделі та сценарну логіку.


### Ключові інваріанти, перевірені тестами

| Інваріант | Тест | Статус |
|-----------|------|--------|
| Base scene = Selected-Model Reference (< 1e-10) | `TestBaseEquivalenceToModelReference` | ✅ 0.00e+00 |
| Q4 2026 і Q4 2027 незалежні | `TestQ4YearQuarterIndependence` | ✅ |
| Cap enforcement ±20% | `TestMonthByMonthAdjustmentApplication` | ✅ |
| Спільна нескоригована траєкторія Model Reference | `test_all_scenarios_reuse_one_model_reference_path` | ✅ |
| Незалежні місячні сценарні коригування | `TestScenarioOutputIndependence` | ✅ |
| Пріоритет місячних оверрайдів | `TestCalculateMacroImpact` | ✅ |
| Точна промо-декомпозиція | `TestCalculatePromoEffect` | ✅ |
| -100% budget deviation allowed | `TestMinus100PercentBudget` | ✅ |

### Методологія валідації

- **Expanding-window walk-forward validation** з неперекривними блоками прогнозу (`step = horizon`)
- Метрики: MAE, RMSE, WAPE, MASE
- Conformal prediction: **оголошений у конфігурації, НЕ реалізований у коді**

---

## Відтворюваність

| Елемент | Значення |
|---------|----------|
| Python версія | 3.13.7 (pinned у `.python-version`) |
| Менеджер пакетів | uv (locked у `uv.lock`) |
| Seed генерації даних | **42** (тренд-шум, сезонність, маркетинг); **142** (природні викиди: `cfg.random_seed + 100`) |
| Seed дефектів якості | **43** (штучні дефекти: дублікати, пропуски, аномалія — окремо від генерації) |
| Model random_state | 42 (GBRegressor, Ridge CV, train/test splits) |
| Залежності | Точні версії зафіксовані у `uv.lock` |

> **Розділення seed'ів**: Основний генератор даних використовує seed 42 для шуму тренду, сезонності та маркетингу. Генерація природних викидів використовує seed 142 (cfg.random_seed + 100). Штучні дефекти якості додаються з seed 43 до **копії** чистих даних. Чистий датасет ніколи не змінюється.

---

## Структура проєкту

```
revenue-forecasting-ml/
├── data/
│   ├── raw/                 # Згенеровані синтетичні дані (gitignored)
│   └── processed/           # Очищені ознаки (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb                    # Exploratory Data Analysis
│   ├── 02_modeling.ipynb               # Model training and comparison
│   ├── 04_forecasting_scenarios.ipynb  # Phase 5.4 — 6 бізнес-виводів (ГОЛОВНИЙ)
│   └── 04_forecasting_scenarios_executed.ipynb  # Предвиконаний з виводами
├── src/
│   └── demand_forecast/
│       ├── __init__.py
│       ├── config.py                 # Dataclass конфігурації
│       ├── data/
│       │   ├── __init__.py
│       │   ├── generate.py           # Генерація синтетичних даних (Phase 2)
│       │   └── features.py           # Інжиніринг ознак
│       ├── eda/                      # 7 модулів (Phase 3)
│       ├── models/
│       │   ├── __init__.py
│       │   ├── baselines.py          # Naive, SeasonalNaive candidate models
│       │   ├── ridge.py              # RidgeForecaster candidate model
│       │   └── gb.py                 # GBForecaster candidate model
│       ├── validation/
│       │   ├── __init__.py
│       │   └── backtest.py           # Walk-forward валідація з розширюваним вікном
│       ├── forecasting/
│       │   ├── __init__.py
│       │   └── predict.py            # Final forecast (conformal declared, not implemented)
│       └── scenarios/                # Phase 5 — портфоліо-демо (production-oriented практики, не розгорнута система)
│           ├── __init__.py
│           ├── config.py             # ScenarioConfig, MacroConfig, etc.
│           ├── factors.py            # Розрахунки макро-факторів
│           ├── adjustments.py        # Demand/marketing/promo ефекти
│           └── forecast.py           # Рекурсивне прогнозування
├── tests/                            # Тестовий набір
│   ├── test_backtest.py
│   ├── test_baselines.py
│   ├── test_data_generation.py
│   ├── test_eda.py
│   ├── test_features.py
│   ├── test_forecasting_predict.py
│   ├── test_models.py
│   ├── test_scenarios_adjustments.py
│   ├── test_scenarios_config.py
│   ├── test_scenarios_factors.py
│   └── test_scenarios_forecast.py
├── reports/figures/                  # Згенеровані графіки (gitignored)
├── docs/technical/                   # Аудити, плани та історія реалізації
│   ├── README.md                     # Навігація документацією
│   ├── audits/                       # Історичні аудити й план дій
│   └── plans/                        # Плани Phase 5.4
├── .github/workflows/ci.yml          # Lint + test + typecheck
├── pyproject.toml                    # Project config, dependencies, tooling
├── uv.lock                           # Locked dependencies
├── run_pipeline.py                   # ТІЛЬКИ СКЕЛЕТОН (TODO comments, не робочий CLI)
├── Makefile                          # Поширені команди
└── README.md                         # Цей файл
```

> **Примітка**: `run_pipeline.py` — лише скелетон із TODO-коментарями, а не робоча CLI-точка входу. Walk-forward валідацію реалізовано в `02_modeling.ipynb` та `src/demand_forecast/validation/backtest.py`; окремого ноутбука `03_backtesting.ipynb` немає.

---

## Швидкий старт

### Передумови

- Python 3.13+
- [uv](https://github.com/astral-sh/uv) (рекомендовано) або pip

### Встановлення

```bash
# Клонування та вхід у проєкт
git clone https://github.com/user-copilot/revenue-forecasting-ml.git
cd revenue-forecasting-ml

# Створення venv та встановлення залежностей
uv sync --all-extras

# Або з pip:
# python -m venv .venv
# source .venv/bin/activate
# pip install -e ".[dev]"

# Реєстрація Jupyter kernel
uv run python -m ipykernel install --user --name=demand-forecast --display-name="Demand Forecast"
```

### Запуск ноутбуків

```bash
# Відкрити Jupyter Lab
uv run jupyter lab
```

Ключовий ноутбук: **`notebooks/04_forecasting_scenarios.ipynb`** — виконує повний Phase 5.4 конвеєр і генерує всі 6 бізнес-виводів.

### Генерація синтетичних даних

```bash
# Генерація тільки чистих даних
uv run python -m demand_forecast.data.generate

# Генерація чистих та брудних датасетів
uv run python -c "
from demand_forecast.data.generate import generate_and_save_data
from demand_forecast.config import config
from pathlib import Path
generate_and_save_data(Path(config.paths.data_raw), include_quality_issues=True)
"
```

---

## Команди розробки

```bash
# Запуск всіх тестів
uv run pytest

# Тести з покриттям
uv run pytest --cov=src/demand_forecast

# Перевірка lint і форматування (як у CI)
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/

# Перевірка типів (усі 27 файлів вихідного коду)
uv run mypy src/demand_forecast

# Запуск конкретних тестових модулів
uv run pytest tests/test_forecasting_predict.py -v
uv run pytest tests/test_scenarios_forecast.py -v
uv run pytest tests/test_data_generation.py -v
```

---

## Ключові технічні рішення

| Аспект | Вибір | Обґрунтування |
|--------|-------|---------------|
| Python | 3.13.7 | Сучасний, pinned для відтворюваності |
| Package manager | uv | Швидкий, надійний locking через `uv.lock` |
| ML бібліотека | scikit-learn (built-in GBR) | Без зовнішніх ML залежностей; прозорий, аудитований |
| Вибір моделі | Validation MAE окремо для кожного горизонту | Кожен горизонт має власного переможця; пріоритет — 12m для річного планування |
| GB гіперпараметри | 300 / 4 / 0.05 / 0.8 | Збалансований bias-variance; перевірено на синтетичних даних |
| Валідація | Expanding window | Придатний для single-series forecasting |
| Uncertainty quantification | Conformal prediction (тільки config) | Оголошений у `ForecastConfig`; НЕ реалізований |
| Конфігурація | Python dataclasses (frozen) | Type-safe, IDE-friendly, валідовані в `__post_init__` |
| Scene архітектура | Одна спільна рекурсивна Reference + незалежні місячні коригування | Запобігає накопиченню сценарного ефекту між місяцями |
| Quarterly ключі | Tuple `(year, quarter)` | Дозволяє Q4 2026 ≠ Q4 2027 незалежність |
| Monthly override precedence | Експліцитно в `MacroConfig.get_factor_score()` | Бізнес-вимога: місячна точність над quarterly |
| Cap на коректировках | ±20% на місяць | Запобігає runaway scene divergence |

---

## Методологічна прозорість

### Призначення проєкту

- **Портфоліо-демонстрація** практик ML engineering, орієнтованих на продакшн
- **Синтетичний end-to-end конвеєр** з відомою ground truth для валідації
- **Інструмент сценарного аналізу** для підтримки бізнес-рішень (what-if exploration)
- **Протестований, типізований, лінтований** (426 тестів пройдено; загальне покриття 92%; перевірки Ruff та mypy успішні)

### Обмеження проєкту

- **Не SKU-level прогнозування** — прогнозує лише сукупну місячну виручку
- **Не production-ready** — синтетичні дані, експертні припущення, немає причинно-наслідкових тверджень
- **Не причинно-наслідкова модель** — макро-фактори це **експертно задані коефіцієнти**, не оцінені з даних
- **Не статистичний довірчий інтервал** — сценарний діапазон (Optimistic–Pessimistic) — це **планова оболонка**, а не прогнозний довірчий інтервал
- **Не conformal prediction** — оголошений у конфігурації, не реалізований у коді

### Експліцитні припущення

1. **Синтетичні дані**: Всі патерни (тренд, сезонність, промо, маркетинг, календар) — **експертно задані**, не вивчені з реальних даних
2. **Адитивна декомпозиція**: Компоненти сумуються лінійно — немає взаємодій у ground truth
3. **Macro impact matrix**: Коефіцієнти — **суб'єктивні експертні вводи** (напр., Military Situation → Market Demand = +0.8)
4. **Marketing effectiveness = 0** у impact matrix; формується лише ручними scene overrides
5. **Sensitivity параметри**: Shared між сценаріями (реалізація) vs scene-specific (оригінальна спека) — задокументована розбіжність
6. **Природні викиди**: ~2% за 3σ динамічно — точна кількість НЕ перевірена (залежить від random draw за seed 42; тест перевіряє діапазон 0–5)
7. **Немає ретренування**: Модель навчена один раз на 94-місячній історії; 14-місячний прогноз використовує лише рекурсивні ознаки

---

## Технічна документація

У проєкті є впорядкований [архів технічної документації](docs/technical/README.md): історичні аудити, плани Phase 5.4, хронологія архітектурних рішень та перевірок. Історичні звіти мають відповідні позначки й не повинні сприйматися як опис поточного стану проєкту.

---

## Серія публікацій у LinkedIn

Проєкт також представлено у вигляді п'ятичастинної двомовної [серії публікацій у LinkedIn](linkedin_publication/README_publication.txt): п'ять дописів англійською та п'ять українською. Архів містить опубліковані тексти й відповідні візуальні матеріали.

---

## Авторство

| Роль | Агент |
|------|-------|
| **Project Owner** | Igor DS |
| **Coordinator / Architect** | ChatGPT |
| **Primary Executor** | Claude Code CLI |
| **Reserve Reviewer** | Codex CLI |

Вигаданих імен авторів не використовується.

---

## Ліцензія

Цей проєкт розповсюджується за ліцензією MIT. Деталі наведено у файлі [LICENSE](LICENSE).

---
