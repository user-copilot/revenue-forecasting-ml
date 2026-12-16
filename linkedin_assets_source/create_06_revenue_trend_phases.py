from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from demand_forecast.config import config
from demand_forecast.data.generate import generate_clean_data


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "linkedin_assets_source"
OUT.mkdir(parents=True, exist_ok=True)

df, _ = generate_clean_data(config.data)
historical = df[df["is_historical"] == 1].copy()
future = df[df["is_forecast"] == 1].copy()

phases = [
    ("2019-01-01", "2022-01-31", "Growth", "Зростання"),
    ("2022-02-01", "2024-09-30", "Decline / War", "Спад / Війна"),
    ("2024-10-01", "2026-10-31", "Recovery", "Відновлення"),
    ("2026-11-01", "2027-12-31", "Forecast*", "Прогноз*"),
]

def millions(x, _):
    return f"${x / 1_000_000:.1f}M"

def make_chart(language: str) -> None:
    is_ua = language == "ua"
    fig, ax = plt.subplots(figsize=(16, 8.5), constrained_layout=True)

    # Phase backgrounds are deliberately subtle; vertical boundaries remain clear.
    for i, (start, end, en_label, ua_label) in enumerate(phases):
        start_dt = __import__("pandas").Timestamp(start)
        end_dt = __import__("pandas").Timestamp(end)
        ax.axvspan(start_dt, end_dt, alpha=0.055 if i % 2 == 0 else 0.025, zorder=0)
        midpoint = start_dt + (end_dt - start_dt) / 2
        ax.text(
            midpoint, 0.975, ua_label if is_ua else en_label,
            transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=11, fontweight="bold"
        )
        if i > 0:
            ax.axvline(start_dt, linewidth=0.9, linestyle=":", alpha=0.7)

    ax.plot(
        historical["date"], historical["total_revenue"],
        linewidth=1.5, marker="o", markersize=3.2,
        label="Фактична виручка (історичні дані)" if is_ua else "Historical revenue (synthetic data)",
        zorder=3,
    )
    ax.plot(
        historical["date"], historical["trend_component"],
        linewidth=2.7,
        label="Базовий тренд (історичний період)" if is_ua else "Baseline trend (historical period)",
        zorder=4,
    )
    ax.plot(
        [historical["date"].iloc[-1], *future["date"].tolist()],
        [historical["trend_component"].iloc[-1], *future["trend_component"].tolist()],
        linewidth=2.7, linestyle="--",
        label="Сценарне продовження тренду — не прогноз ML-моделі" if is_ua else "Scenario trend extension — not the ML model forecast",
        zorder=4,
    )

    forecast_start = future["date"].iloc[0]
    ax.axvline(forecast_start, linewidth=1.4, linestyle="--", alpha=0.85)
    ax.annotate(
        "Початок прогнозного періоду" if is_ua else "Forecast period begins",
        xy=(forecast_start, 0.08), xycoords=("data", "axes fraction"),
        xytext=(8, 0), textcoords="offset points",
        rotation=90, ha="left", va="bottom", fontsize=9
    )

    ax.set_xlim(historical["date"].iloc[0], future["date"].iloc[-1])
    ax.set_ylim(0.75e6, 2.35e6)
    ax.yaxis.set_major_formatter(FuncFormatter(millions))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    if is_ua:
        ax.set_title(
            "Динаміка виручки та базового тренду: 2019–2027",
            fontsize=19, fontweight="bold", pad=22
        )
        ax.set_ylabel("Місячна виручка, USD", fontsize=12)
        ax.set_xlabel("Період", fontsize=12)
        footnote = (
            "* Після жовтня 2026 року показано продовження сценарного тренду. "
            "Це не прогноз обраної ML-моделі. Історична виручка — синтетичні дані."
        )
    else:
        ax.set_title(
            "Revenue History and Baseline Trend: 2019–2027",
            fontsize=19, fontweight="bold", pad=22
        )
        ax.set_ylabel("Monthly revenue, USD", fontsize=12)
        ax.set_xlabel("Period", fontsize=12)
        footnote = (
            "* After October 2026, the chart shows the scenario trend extension, "
            "not the selected ML model forecast. Historical revenue is synthetic."
        )

    ax.legend(loc="lower left", frameon=True, fontsize=10)
    fig.text(0.01, -0.015, footnote, ha="left", va="top", fontsize=9, wrap=True)
    fig.savefig(OUT / f"06_revenue_trend_phases_{language}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


make_chart("en")
make_chart("ua")
print("Created:")
for path in sorted(OUT.glob("06_revenue_trend_phases_*.png")):
    print(f"{path} | {path.stat().st_size:,} bytes")
print("Historical rows:", len(historical))
print("Future trend rows:", len(future))
print("Trend checkpoints:")
for date in ["2019-01-01", "2022-01-01", "2024-09-01", "2026-10-01", "2027-12-01"]:
    row = df.loc[df["date"] == date].iloc[0]
    print(date, f"${row['trend_component']:,.0f}")
