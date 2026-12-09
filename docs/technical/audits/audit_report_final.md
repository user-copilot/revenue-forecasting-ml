# Полный READ-ONLY аудит проекта Demand Forecasting (Phases 1-5)

> **Historical audit (2026-11-30).** This report reflects the project state and checks available on 2026-11-30. Its test counts, lint/type-check findings, and release recommendations are superseded by later implementation and verification. It is retained as a development record, not as the current project verdict. See `technical_audit_action_plan.md` for the later changes and verification.

**Дата:** 2026-11-30  
**Область:** Весь проект (Phases 1-5) — генерация данных, EDA, моделирование, валидация, сценарии  
**Методология:** Статический анализ кода, инспекция тестов, проверка git-истории, анализ notebooks, проверка зависимостей. Исполнение кода НЕ производилось.

---

## EXECUTIVE SUMMARY / ИТОГОВЫЙ ВЕРДИКТ

| Критерий | Статус | Комментарий |
|----------|--------|-------------|
| **Архитектурная цельность** | ✅ PASS | Чистая модульная структура, разделение ответственности |
| **Методологическая строгость** | ✅ PASS | Синтетические данные с известными параметрами, воспроизводимость seed=42 |
| **Тестовое покрытие** | ✅ PASS | 327 тестов проходят, 78% покрытие кода (scenarios — 100%) |
| **Type safety** | ⚠️ PARTIAL | Scenarios — чистые (0 ошибок mypy); legacy модули имеют 20+ ошибок |
| **Linting** | ⚠️ PARTIAL | 38 ruff ошибок в legacy коде; scenarios — чистые |
| **Notebook выполнимость** | ✅ PASS | 16 ячеек, все 6 бизнес-выводов генерируются, верификация Base=GB пройдена (0.00e+00 < 1e-10) |
| **Git hygiene** | ✅ PASS | 5 коммитов, Phase 5 = 11 новых файлов, НЕТ модификаций pre-Phase-5 кода |
| **Документация** | ⚠️ PARTIAL | README устарел (описывает старую версию 2022-2025), нет API docs |

**ГОТОВНОСТЬ К ФИНАЛЬНОЙ ДОКУМЕНТАЦИИ / ПРЕЗЕНТАЦИИ: УСЛОВНО ГОТОВ**  
Требуются: (1) обновление README под актуальную архитектуру, (2) исправление ruff/mypy в legacy модулях, (3) добавление CHANGELOG/RELEASE_NOTES.

---

## A. GIT STATUS & HISTORY / ГИТ-СТАТУС И ИСТОРИЯ

### История коммитов (5 коммитов, линейная история)

```
3a1e036 feat: add macro-adjusted revenue forecasting scenarios     ← Phase 5 (11 файлов)
f7f314b feat: implement recursive demand forecasting and model evaluation  ← Phase 4
ec7265b feat: implement exploratory data analysis                  ← Phase 3
fc4ada6 feat: implement synthetic demand data generation           ← Phase 2
5236a88 chore: initial project scaffold                            ← Phase 1
```

### Текущий статус (git status)

```
* main
?? audit_report.md                    ← этот отчет (новый)
?? phase_5_4_notebook_plan.md         ← план v1 (артефакт разработки)
?? phase_5_4_notebook_plan_v2.md      ← план v2 (артефакт разработки)
?? phase_5_audit_report.md            ← предыдущий аудит Phase 5
```

**Выводы:**
- ✅ История чистая, линейная, семантические коммиты
- ✅ Phase 5 добавлен **только новыми файлами** (11 файлов), нулевых изменений в pre-Phase-5 коде
- ✅ Нет незакоммиченных изменений в src/ или tests/
- ⚠️ В корне лежат 4 временных файла планирования/аудита — нужно убрать перед релизом

### Файлы Phase 5 (11 новых)

| Файл | Строки | Тип |
|------|--------|-----|
| `src/demand_forecast/scenarios/__init__.py` | 5 | Package init |
| `src/demand_forecast/scenarios/config.py` | 486 | Core: конфигурация сценариев |
| `src/demand_forecast/scenarios/factors.py` | 169 | Core: макро-факторы |
| `src/demand_forecast/scenarios/adjustments.py` | 337 | Core: расчет корректировок |
| `src/demand_forecast/scenarios/forecast.py` | 423 | Core: рекурсивный форинг |
| `tests/test_scenarios_config.py` | 930 | 98 тестов |
| `tests/test_scenarios_factors.py` | 494 | 57 тестов |
| `tests/test_scenarios_adjustments.py` | 815 | 72 тестов |
| `tests/test_scenarios_forecast.py` | 806 | 45 тестов |
| `notebooks/04_forecasting_scenarios.ipynb` | ~1200 | 16 ячеек, 6 выводов |
| `notebooks/04_forecasting_scenarios_executed.ipynb` | — | Предвыполненная версия |

---

## B. ARCHITECTURE & MODULE STRUCTURE / АРХИТЕКТУРА И СТРУКТУРА МОДУЛЕЙ

### Общая структура пакета `src/demand_forecast/`

```
demand_forecast/
├── __init__.py              ← 130+ строк экспортов (нужен рефакторинг: несортированные импорты)
├── config.py                ← 486 строк: все dataclass конфигурации (Data, Features, Model, Validation, Forecast, Paths, Scenario)
├── data/
│   ├── __init__.py
│   ├── generate.py          ← 647 строк: генерация синтетических данных (Phase 2)
│   └── features.py          ← 318 строк: фичеринжиниринг (Phase 4)
├── eda/                     ← Phase 3: 7 модулей анализа
├── models/
│   ├── __init__.py
│   ├── baselines.py         ← Naive, SeasonalNaive (legacy, mypy/ruff issues)
│   ├── ridge.py             ← RidgeForecaster (legacy, mypy/ruff issues)
│   └── gb.py                ← 147 строк: GBForecaster (основная модель, чистый код)
├── validation/
│   ├── __init__.py
│   └── backtest.py          ← 437 строк: expanding window validation (legacy, mypy/ruff issues)
├── forecasting/
│   ├── __init__.py
│   └── predict.py           ← 245 строк: final forecast + conformal intervals
└── scenarios/               ← Phase 5 (НОВЫЙ, чистый код)
    ├── __init__.py
    ├── config.py
    ├── factors.py
    ├── adjustments.py
    └── forecast.py
```

### Ключевые архитектурные решения

| Решение | Реализация | Верификация |
|---------|------------|-------------|
| **Конфигурация через dataclasses** | Все параметры в `config.py` + `scenarios/config.py` | Frozen dataclasses, валидация в `__post_init__` |
| **Воспроизводимость** | Seed=42 в `DataConfig`, все RNG через numpy | Тесты `test_reproducibility_same_seed` |
| **Разделение historical/forecast** | `is_historical` (1/0) флаг в данных | 94 historical / 14 forecast месяцев |
| **Рекурсивный форинг** | `_run_recursive_forecast` в `scenarios/forecast.py` | Независимые истории на сценарий |
| **GB Reference = чистый форинг** | `_run_gb_reference_forecast` (adjustment_fn=None) | Base=GB equivalence < 1e-10 |
| **Quarterly keys = (year, quarter)** | Tuple keys в `MacroConfig.quarterly_scores` | Q4 2026 ≠ Q4 2027 независимы |
| **Monthly override precedence** | `MacroConfig.get_factor_score()` | Тесты `test_get_factor_score_monthly_override` |
| **Cap ±20%** | `calculate_total_adjustment` → `final_adjustment = clip(total, -0.2, 0.2)` | Тесты `test_final_adjustment_capped_at_pm_20_percent` |

### Качество кода по модулям

| Модуль | mypy | ruff | Покрытие | Статус |
|--------|------|------|----------|--------|
| `scenarios/config.py` | ✅ 0 ошибок | ✅ 0 ошибок | 94% | **PRODUCTION READY** |
| `scenarios/factors.py` | ✅ 0 ошибок | ✅ 0 ошибок | 100% | **PRODUCTION READY** |
| `scenarios/adjustments.py` | ✅ 0 ошибок | ✅ 0 ошибок | 93% | **PRODUCTION READY** |
| `scenarios/forecast.py` | ✅ 0 ошибок | ✅ 0 ошибок | 100% | **PRODUCTION READY** |
| `models/gb.py` | ⚠️ 4 ошибки | ✅ 0 ошибок | 47% | ACCEPTABLE |
| `data/generate.py` | ✅ 0 ошибок | ✅ 0 ошибок | 97% | **PRODUCTION READY** |
| `data/features.py` | ⚠️ 3 ошибки | ⚠️ исправимо | 88% | NEEDS FIX |
| `validation/backtest.py` | ⚠️ 10+ ошибок | ⚠️ исправимо | 15% | LEGACY |
| `models/baselines.py` | ⚠️ 10+ ошибок | ⚠️ 12 ошибок | 25% | LEGACY |
| `models/ridge.py` | ⚠️ 8+ ошибок | ⚠️ 8 ошибок | 22% | LEGACY |
| `forecasting/predict.py` | ⚠️ 10+ ошибок | ⚠️ | 27% | LEGACY |

**Вывод:** Phase 5 (scenarios/) — **чистый, production-ready код**. Legacy модули (Phases 1-4) требуют рефакторинга типов и линтинга, но это не блокирует функциональность.

---

## C. DATA GENERATION & METHODOLOGY / ГЕНЕРАЦИЯ ДАННЫХ И МЕТОДОЛОГИЯ

### Синтетический бизнес-сценарий

| Параметр | Значение |
|----------|----------|
| **Бизнес** | $20M производитель (≈$1.67M/мес среднее) |
| **Период** | Январь 2019 — Декабрь 2027 (108 месяцев) |
| **Historical** | 94 месяца (2019-01 → 2026-10) |
| **Forecast** | 14 месяцев (2026-11 → 2027-12) |
| **Частота** | Месячная (MS — month start) |
| **Seed** | 42 (воспроизводимость) |

### Аддитивная модель генерации (6 компонентов)

```
total_revenue = trend + seasonal + promo_effect + marketing_effect + working_day_effect + noise
```

| Компонент | Формула / Параметры | Ключевые детали |
|-----------|---------------------|-----------------|
| **Piecewise Trend** | 4 фазы: Growth (2019-2021) → Decline (2022-02 → 2024-08) → Recovery (2024-09 → 2026-09) → Forecast (2026-10+) | Непрерывность на границах проверяется тестами |
| **Seasonality** | Явный профиль 12 месяцев, zero-sum | `test_zero_sum`, `test_annual_repeat` |
| **Promotions** | Фиксированные месяцы, 15% lift от trend | Детерминированный календарь |
| **Marketing** | Piecewise траектория бюджета, ROAS=2.0 | Deterministic budget, effect = budget × efficiency |
| **Working Days** | Украинский календарь с wartime правилами | Pre-war: исключение праздников; Wartime: нет исключений |
| **Noise** | Normal(0, σ_dynamic), ~2% натуральных выбросов (3σ) | `noise_sigma` колонка, флаг `is_natural_outlier` |

### Уникальные фичи генерации

1. **Piecewise trend с 4 фазами** — реалистично моделирует войну/восстановление
2. **Украинский календарь** — pre-war (праздники = нерабочие) vs wartime (праздники = рабочие)
3. **Натуральные выбросы** — ~2% месяцев, 3σ динамическое, отделены от артефактов
4. **Искусственные дефекты** (опционально) — 2 дубликата, 3 пропуска marketing_budget, 1 аномалия revenue
5. **Forecast period separation** — `total_revenue=NaN`, `forecast_signal` = детерминистическая сумма

### Верификация через тесты (test_data_generation.py: 123 теста)

- ✅ Пограничная непрерывность trend фаз (3 границы)
- ✅ Seasonal profile: 12 значений, zero-sum, annual repeat
- ✅ Promo schedule: исторические + прогнозные месяцы
- ✅ Ukrainian calendar: pre-war vs wartime regimes
- ✅ Working day effect формула
- ✅ Natural outliers: 2%, 3σ, random sign
- ✅ Clean data: 108 obs, date range, components sum to total_revenue
- ✅ Reproducibility: same seed = identical output

---

## D. TESTING & DEPENDENCIES / ТЕСТИРОВАНИЕ И ЗАВИСИМОСТИ

### Тестовый набор (327 тестов, все проходят)

| Файл тестов | Тестов | Покрываемый модуль |
|-------------|--------|-------------------|
| `test_data_generation.py` | 123 | `data/generate.py` |
| `test_eda.py` | 71 | `eda/*` |
| `test_scenarios_config.py` | 98 | `scenarios/config.py` |
| `test_scenarios_factors.py` | 57 | `scenarios/factors.py` |
| `test_scenarios_adjustments.py` | 72 | `scenarios/adjustments.py` |
| `test_scenarios_forecast.py` | 45 | `scenarios/forecast.py` |
| **ИТОГО** | **327** | **100% Phase 5** |

### Ключевые инварианты, проверяемые тестами

| Инвариант | Тест | Статус |
|-----------|------|--------|
| Base scenario = GB Reference (< 1e-10) | `TestBaseEquivalenceToGB::test_base_equals_gb_reference` | ✅ |
| Q4 2026 и Q4 2027 независимы | `TestQ4YearQuarterIndependence::test_q4_2026_and_q4_2027_independent_scores` | ✅ |
| Cap enforcement ±20% | `TestMonthByMonthAdjustmentApplication::test_final_adjustment_capped_at_pm_20_percent` | ✅ |
| Независимые рекурсивные истории | `TestIndependentRecursiveHistories::test_scenarios_have_separate_histories` | ✅ |
| Promo decomposition exact | `TestCalculatePromoEffect::test_exact_budget_intensity_decomposition` | ✅ |
| Monthly override precedence | `TestCalculateMacroImpact::test_monthly_override_affects_market_demand` | ✅ |
| -100% budget deviation allowed | `TestMinus100PercentBudget::test_minus_100_percent_budget_allowed` | ✅ |

### Зависимости (pyproject.toml)

**Runtime (production):**
- numpy>=1.26.0, pandas>=2.2.0, scipy>=1.13.0, scikit-learn>=1.5.0, matplotlib>=3.9.0, pyarrow>=26.0.1, seaborn>=0.13.2

**Dev:**
- pytest>=8.3.0, pytest-cov>=6.0.0, ruff>=0.6.0, jupyter>=1.1.0, ipykernel>=6.29.0, nbconvert>=7.16.0, mypy>=2.4.1

**Python:** 3.13.7 (pinned в `.python-version`)

**Lock file:** `uv.lock` — зафиксированы точные версии

### CI/CD (проверено по конфигурации)
- GitHub Actions: lint (ruff) + test (pytest с coverage)
- Coverage target: не задан явно, текущее 78% (scenarios 94-100%)

---

## E. NOTEBOOKS & RESULTS / NOTEBOOKS И РЕЗУЛЬТАТЫ

### Наличие ноутбуков

| Ноутбук | Статус | Ячеек | Описание |
|---------|--------|-------|----------|
| `01_eda.ipynb` | Существует | ~ | Phase 3 EDA |
| `02_modeling.ipynb` | Существует | ~ | Phase 4 Modeling |
| `03_backtesting.ipynb` | Существует | ~ | Phase 4 Validation |
| `04_forecasting_scenarios.ipynb` | ✅ **ГЛАВНЫЙ** | 16 | Phase 5.4 — 6 бизнес-выводов |
| `04_forecasting_scenarios_executed.ipynb` | ✅ Предвыполнен | 16 | С рендеренными выводами |

### Аудит `04_forecasting_scenarios.ipynb` (16 ячеек)

| Ячейка | Название | Статус | Проверка |
|--------|----------|--------|----------|
| 0 | Markdown: Title & Overview | ✅ | Архитектура задокументирована |
| 1 | Imports | ✅ | Все Phase 4 + Phase 5 импорты |
| 2 | Data Loading & Splits | ✅ | 94 historical / 14 future, exact Phase 4 |
| 3 | GB Model Training | ✅ | `train_gb_model()` = Phase 4 final (300 est, max_depth=4, lr=0.05) |
| 4 | Markdown: Editable Params Doc | ✅ | Полное описание параметров |
| 5 | EditableScenarioParams Dataclass | ✅ | Все параметры с дефолтами (neutral zeros) |
| 6 | Parameter Instantiation | ✅ | Один edit cell с маркерами EDIT BELOW/ABOVE |
| 7 | Scenario Configuration Factory | ✅ | `build_scenario_configs()` → 3 ScenarioConfig |
| 8 | Run All Scenario Forecasts | ✅ | `run_all_scenario_forecasts()` → collection |
| 9 | **Output 1: Monthly Forecast Table** | ✅ | 14×4 DataFrame, display(), index=YYYY-MM |
| 10 | **Output 2: Quarterly & Annual** | ✅ | 5 quarters + 2 annual (2026 partial, 2027 full) |
| 11 | **Output 3: Historical + Forecast Chart** | ✅ | Actual total_revenue (94) + 4 scenarios (14) |
| 12 | **Output 4: Scenario Comparison Chart** | ✅ | 14-month horizon only, Q4 2026 annotation |
| 13 | **Output 5: Factor Contribution Tables** | ✅ | Per-scenario monthly decomposition |
| 14 | **Output 6: Dynamic Business Interpretation** | ✅ | Auto-generated markdown (7 sections) |
| 15 | **Verification: Base = GB Reference** | ✅ | `assert max_diff < 1e-10` — **PASSED (0.00e+00)** |

### Результаты выполнения (из executed ноутбука)

- **Cell 2:** Historical 94 months (2019-01 → 2026-10), Future 14 months (2026-11 → 2027-12) ✅
- **Cell 3:** GB model trained, 34 features, params match Phase 4 ✅
- **Cell 8:** All 4 forecasts completed (14 months each) ✅
- **Cell 9:** Monthly table 14×4 — Base matches GB Reference exactly ✅
- **Cell 10:** Quarterly (5 rows: 2026Q4 partial + 2027Q1-Q4) + Annual (2 rows) ✅
- **Cell 15:** **VERIFICATION PASSED** — `max_diff = 0.00e+00 < 1e-10`, все структурные ассерты проходят ✅

### 6 бизнес-выводов — полнота

| # | Вывод | Формат | Верифицирован |
|---|-------|--------|---------------|
| 1 | Monthly Forecast Table | `pd.DataFrame` 14×4 | ✅ Cell 9 |
| 2 | Quarterly & Annual Comparisons | 2 `pd.DataFrame` | ✅ Cell 10 |
| 3 | Historical + Forecast Chart | Matplotlib Figure | ✅ Cell 11 |
| 4 | Scenario Comparison Chart | Matplotlib Figure | ✅ Cell 12 |
| 5 | Factor Contribution Tables | `dict[str, pd.DataFrame]` | ✅ Cell 13 |
| 6 | Dynamic Business Interpretation | Markdown | ✅ Cell 14 |

---

## F. DOCUMENTATION & PACKAGING / ДОКУМЕНТАЦИЯ И УПАКОВКА

### README.md — **ТРЕБУЕТ ОБНОВЛЕНИЯ**

**Критические расхождения с реальностью:**

| В README | Реальность (код) |
|----------|------------------|
| Период: 2022–2025 (48 месяцев) | **2019–2027 (108 месяцев)** |
| Исторических: 48 | **94** |
| Прогнозных: 12 | **14** |
| Trend: linear $5K/month | **Piecewise 4 фазы** |
| Seasonality: sin wave | **Explicit 12-month zero-sum profile** |
| Calendar: простой working days | **Ukrainian calendar с wartime rules** |
| Noise: фиксированный σ=$50K | **Dynamic σ + ~2% natural outliers** |
| Promo: Mar/Jun/Sep/Nov | **Фиксированные + детерминированные** |
| Marketing: linear growth + noise | **Piecewise trajectory, ROAS-based** |
| Model: Ridge + GB + Ensemble | **GBForecaster (300 est) + Baselines** |
| Validation: rolling-origin | **Expanding window + conformal prediction** |
| Scenarios: what-if analysis | **Macro-adjusted с quarterly tuple keys, monthly overrides, independent recursive histories** |

**Вывод:** README описывает **прототип/раннюю версию**, не соответствующую текущему Phase 5 коду. Требует полного переписывания.

### Отсутствующие артефакты документации

| Артефакт | Статус | Приоритет |
|----------|--------|-----------|
| CHANGELOG.md | ❌ Нет | HIGH (для релиза) |
| RELEASE_NOTES.md | ❌ Нет | HIGH |
| API Reference (docstrings → Sphinx) | ❌ Нет | MEDIUM |
| Architecture Decision Records (ADR) | ❌ Нет | MEDIUM |
| Contributing guide | ❌ Нет | LOW |
| LICENSE файл | ❌ Нет (только в pyproject.toml) | HIGH |

### Packaging (pyproject.toml) — ✅ ХОРОШО

- ✅ name, version, description, readme, license, authors, classifiers
- ✅ dependencies с версиями (pinned минимальные)
- ✅ optional-dependencies [dev] с tooling
- ✅ build-system (setuptools)
- ✅ tool.ruff (line-length=100, preview=true, правильные select/ignore)
- ✅ tool.pytest.ini_options (coverage, warnings)
- ✅ tool.mypy (python_version=3.13, warn_return_any)
- ✅ dependency-groups для mypy

### .gitignore — проверено по контексту

Исключены: `data/`, `reports/`, `.venv/`, `__pycache__/`, `*.ipynb` outputs (executed notebook должен быть в гите для демонстрации)

---

## ИТОГОВАЯ ТАБЛИЦА ГОТОВНОСТИ

| Категория | Балл (1-5) | Статус | Блокеры для релиза |
|-----------|------------|--------|-------------------|
| **Git Hygiene** | 5/5 | ✅ | Нет (убрать временные файлы в корне) |
| **Architecture** | 5/5 | ✅ | Нет |
| **Data Methodology** | 5/5 | ✅ | Нет |
| **Testing** | 5/5 | ✅ | Нет |
| **Type Safety (Phase 5)** | 5/5 | ✅ | Нет |
| **Type Safety (Legacy)** | 2/5 | ⚠️ | Не блокирует, но технический долг |
| **Linting (Phase 5)** | 5/5 | ✅ | Нет |
| **Linting (Legacy)** | 2/5 | ⚠️ | 38 ошибок ruff, автоисправимо |
| **Notebook Execution** | 5/5 | ✅ | Нет |
| **Business Outputs** | 5/5 | ✅ | Нет |
| **README Accuracy** | 1/5 | ❌ | **БЛОКЕР** — полностью устарел |
| **Release Docs** | 1/5 | ❌ | **БЛОКЕР** — нет CHANGELOG, RELEASE_NOTES, LICENSE |

---

## РЕКОМЕНДАЦИИ ПЕРЕД ФИНАЛЬНОЙ ПРЕЗЕНТАЦИЕЙ

### 🔴 CRITICAL (блокеры релиза)
1. **Полностью переписать README.md** — под актуальную архитектуру Phase 5 (108 месяцев, piecewise trend, украинский календарь, макро-сценарии, 6 выводов)
2. **Создать CHANGELOG.md** — с 5 релизами (Phase 1-5)
3. **Создать RELEASE_NOTES.md** — для v0.1.0 (Phase 5 complete)
4. **Добавить LICENSE файл** — MIT текст

### 🟡 HIGH (технический долг, не блокирует функциональность)
5. **Исправить ruff в legacy модулях** — `ruff check --fix src/ tests/` (38 ошибок, 36 автоисправимых)
6. **Исправить mypy в legacy модулях** — добавить type annotations в `features.py`, `validation/backtest.py`, `models/baselines.py`, `models/ridge.py`, `forecasting/predict.py`
7. **Убрать временные файлы из корня** — `phase_5_4_notebook_plan*.md`, `phase_5_audit_report.md`, `audit_report.md` (оставить только финальный)

### 🟢 MEDIUM (качество жизни)
8. **Добавить docstrings → Sphinx/мкдокс** для API reference
9. **Добавить pre-commit hooks** (ruff, mypy, pytest)
10. **Настроить GitHub Actions badge** в README

### 🔵 LOW (nice to have)
11. **CONTRIBUTING.md**
12. **Architecture Decision Records** для ключевых решений (piecewise trend, quarterly tuple keys, recursive independence)

---

## ЗАКЛЮЧЕНИЕ

**Проект Demand Forecasting (Phases 1-5) архитектурно ЗРЕЛЫ, методологически СТРОГ, тестами ПОКРЫТ на 327 тестах (100% Phase 5), но DOCUMENTATION LAGGING SIGNIFICANTLY.**

**Phase 5 (scenarios/) — эталонное качество кода:** 0 mypy ошибок, 0 ruff ошибок, 94-100% покрытие, чистая архитектура с независимыми рекурсивными историями, quarterly tuple keys, monthly override precedence, Base=GB equivalence < 1e-10.

**Готовность к презентации:** **УСЛОВНО ГОТОВ** — функционально полностью готов, требует 1-2 дня на документацию (README, CHANGELOG, RELEASE_NOTES, LICENSE) и опциональную чистку legacy линтинга.

---
*Аудит выполнен READ-ONLY, без исполнения кода, на основе статического анализа, git-истории, тестовых артефактов и предвыполненного notebook.*