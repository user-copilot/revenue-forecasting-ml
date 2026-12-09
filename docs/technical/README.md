# Technical Documentation / Технічна документація

This folder preserves the project's engineering history: audits, design plans, implementation decisions, and verification records. These documents are supplementary to the current source code and the bilingual root README.

Ця папка зберігає інженерну історію проєкту: аудити, плани проєктування, архітектурні рішення та результати перевірок. Документи доповнюють актуальний вихідний код і двомовний README у корені репозиторію.

## Start here / З чого почати

1. **[Technical audit and implementation action plan](audits/technical_audit_action_plan.md)** — the chronological record of the validation, modeling, and scenario-forecasting improvements, including the approved horizon-specific model selection and Independent Adjustment design. This is the most useful document for understanding how the current implementation evolved.
   **Технічний аудит і план реалізації** — хронологія покращень валідації, моделей і сценарного прогнозування, включно з вибором моделей за горизонтами та затвердженою логікою Independent Adjustment. Це головний документ для розуміння еволюції поточної реалізації.
2. **[Updated Phase 5.4 technical plan](plans/phase_5_4_notebook_plan_v2.md)** — the current design record for the scenario notebook, including Addendum 9 (horizon-specific model selection) and Addendum 10 (Independent Adjustment).
   **Оновлений технічний план Phase 5.4** — актуальна фіксація дизайну сценарного ноутбука, включно з Addendum 9 та Addendum 10.

## Audit history / Історія аудитів

| Document | Date / Дата | Status / Статус |
|---|---|---|
| [Phase 5.2 audit](audits/audit_report.md) | 2026-11-27 | Historical snapshot; findings were subsequently addressed or superseded. / Історичний зріз; зауваження згодом були виправлені або втратили актуальність. |
| [Full project audit](audits/audit_report_final.md) | 2026-11-30 | Historical snapshot of Phases 1–5; its readiness verdict and test counts are superseded. / Історичний аудит фаз 1–5; вердикт готовності та кількість тестів застаріли. |
| [Phase 5 audit](audits/phase_5_audit_report.md) | 2026-11-30 (baseline reviewed 2026-12-07) | Superseded for current scenario behavior; retained to show the earlier design and review. / Не описує поточну поведінку сценаріїв; збережений як історія попереднього дизайну й перевірки. |

## Design plans / Плани проєктування

- **[Phase 5.4 plan — v1](plans/phase_5_4_notebook_plan.md)** — original GB-only plan; superseded by v2. / Початковий план лише з GB; замінений версією v2.
- **[Phase 5.4 plan — v2](plans/phase_5_4_notebook_plan_v2.md)** — updated plan with horizon-specific model selection and Independent Adjustment semantics. / Оновлений план із вибором моделі за горизонтами та логікою Independent Adjustment.

## How to interpret these records / Як читати ці матеріали

- Dates and test counts inside historical reports describe the project state at the time of each audit; they are not current status indicators.
- For current behavior, prefer the root `README.md`, the source code, the current tests, and the latest verification results recorded in the technical action plan.
- No historical report should override a later approved decision or a verified implementation.

- Дати й кількість тестів у старих звітах відображають стан проєкту на момент відповідного аудиту, а не поточний стан.
- Для розуміння актуальної поведінки використовуйте кореневий `README.md`, вихідний код, поточні тести та останні результати перевірок у технічному плані.
- Жоден історичний звіт не має переваги над пізнішим затвердженим рішенням або перевіреною реалізацією.
