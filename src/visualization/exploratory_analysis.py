"""
Exploratory analysis of the four-city historical dataset (2019-2024).

Replaces the earlier Dublin-only analysis. Writes figures to
reports/figures/ and a per-city summary to reports/eda_city_summary.csv.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd

from src.visualization.style import (
    CITIES,
    DIVERGING_LIGHT,
    LIGHT,
    SEQUENTIAL_BLUE,
    city_colors,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "weather_multicity_2019_2024.parquet"
)
OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "eda_city_summary.csv"

VARIABLES = {
    "temperature_2m": "Temperature (°C)",
    "relative_humidity_2m": "Relative humidity (%)",
    "precipitation": "Precipitation (mm)",
    "wind_speed_10m": "Wind speed (km/h)",
}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
COLORS = city_colors(LIGHT)


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(LIGHT["grid"])
    ax.tick_params(colors=LIGHT["muted"], labelsize=9)
    ax.yaxis.label.set_color(LIGHT["muted"])
    ax.xaxis.label.set_color(LIGHT["muted"])
    ax.grid(True, axis="y", color=LIGHT["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def label_line_ends(ax, series_by_city, legend=True):
    """Direct labels at line ends (identity is never colour alone)."""

    low, high = ax.get_ylim()
    min_gap = (high - low) * 0.045

    # Sort by end value and push labels apart so they never overlap.
    ends = sorted(
        (series.iloc[-1], city, series.index[-1])
        for city, series in series_by_city.items()
    )
    positions = []
    for value, _, _ in ends:
        positions.append(
            value if not positions else max(value, positions[-1] + min_gap)
        )

    for (_, city, x), y in zip(ends, positions):
        ax.annotate(
            city,
            xy=(x, y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=LIGHT["text"],
            annotation_clip=False,
        )

    if legend:
        ax.legend(
            [plt.Line2D([], [], color=COLORS[c], linewidth=2)
             for c in series_by_city],
            list(series_by_city),
            frameon=False, fontsize=9, ncol=len(series_by_city),
            loc="lower right", bbox_to_anchor=(1.0, 1.0),
        )


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / name, dpi=200, facecolor=LIGHT["surface"])
    plt.close(fig)


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Processed dataset not found: {DATA_PATH}")
    df = pd.read_parquet(DATA_PATH)
    df["time"] = pd.to_datetime(df["time"])
    return df.sort_values(["location", "time"]).reset_index(drop=True)


def city_summary(df):
    years = df["time"].dt.year.nunique()
    summary = df.groupby("location").agg(
        records=("temperature_2m", "size"),
        mean_temperature=("temperature_2m", "mean"),
        min_temperature=("temperature_2m", "min"),
        max_temperature=("temperature_2m", "max"),
        mean_humidity=("relative_humidity_2m", "mean"),
        annual_precipitation_mm=("precipitation", lambda s: s.sum() / years),
        wet_hour_share=("precipitation", lambda s: (s > 0.1).mean()),
        mean_wind_speed=("wind_speed_10m", "mean"),
    )
    return summary.reindex(CITIES).round(3)


def plot_daily_temperature(df):
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ends = {}
    for city in CITIES:
        daily = (
            df[df["location"] == city]
            .set_index("time")["temperature_2m"]
            .resample("D").mean()
            .rolling(30, center=True, min_periods=15).mean()
            .dropna()
        )
        ax.plot(daily.index, daily, color=COLORS[city], linewidth=1.6)
        ends[city] = daily
    label_line_ends(ax, ends)
    ax.set_title("Daily mean temperature, 30-day smoothed (2019–2024)",
                 loc="left", fontsize=12, color=LIGHT["text"])
    ax.set_ylabel("Temperature (°C)")
    style_axes(ax)
    save(fig, "hourly_temperature.png")


def plot_monthly_temperature(df):
    monthly = (
        df.assign(month=df["time"].dt.month)
        .groupby(["location", "month"])["temperature_2m"].mean()
        .unstack(0)[CITIES]
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    for city in CITIES:
        ax.plot(monthly.index, monthly[city], color=COLORS[city],
                linewidth=2, marker="o", markersize=5)
    label_line_ends(ax, {c: monthly[c] for c in CITIES})
    ax.set_xticks(range(1, 13), MONTHS)
    ax.set_xlim(0.7, 13.2)
    ax.set_title("Average temperature by month and city",
                 loc="left", fontsize=12, color=LIGHT["text"])
    ax.set_ylabel("Temperature (°C)")
    style_axes(ax)
    save(fig, "monthly_temperature.png")


def plot_diurnal_cycle(df):
    df = df.assign(
        hour=df["time"].dt.hour,
        season=df["time"].dt.month.map(
            lambda m: "Summer (Jun–Aug)" if m in (6, 7, 8)
            else "Winter (Dec–Feb)" if m in (12, 1, 2) else None
        ),
    ).dropna(subset=["season"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    seasons = ["Winter (Dec–Feb)", "Summer (Jun–Aug)"]
    cycles = {}
    for ax, season in zip(axes, seasons):
        cycle = (
            df[df["season"] == season]
            .groupby(["location", "hour"])["temperature_2m"].mean()
            .unstack(0)[CITIES]
        )
        cycles[season] = cycle
        for city in CITIES:
            ax.plot(cycle.index, cycle[city], color=COLORS[city],
                    linewidth=2)
    # Label after both panels are drawn so the shared y-range is final.
    for ax, season in zip(axes, seasons):
        label_line_ends(
            ax, {c: cycles[season][c] for c in CITIES},
            legend=season == seasons[-1],
        )
    for ax, season in zip(axes, seasons):
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlim(0, 26)
        ax.set_xlabel("Hour of day (Irish time)")
        ax.set_title(season, loc="left", fontsize=11, color=LIGHT["text"])
        style_axes(ax)
    axes[0].set_ylabel("Temperature (°C)")
    fig.suptitle("Daily temperature cycle", x=0.01, ha="left",
                 fontsize=12, color=LIGHT["text"])
    save(fig, "diurnal_cycle.png")


def plot_hour_month_heatmap(df):
    grid = (
        df.assign(hour=df["time"].dt.hour, month=df["time"].dt.month)
        .groupby(["hour", "month"])["temperature_2m"].mean()
        .unstack("month")
    )
    cmap = LinearSegmentedColormap.from_list("seq", SEQUENTIAL_BLUE)
    fig, ax = plt.subplots(figsize=(10, 6))
    image = ax.imshow(grid, aspect="auto", cmap=cmap, origin="lower")
    ax.set_xticks(range(12), MONTHS)
    ax.set_yticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_title("Mean temperature by hour and month (all four cities)",
                 loc="left", fontsize=12, color=LIGHT["text"])
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("°C", color=LIGHT["muted"])
    ax.tick_params(colors=LIGHT["muted"], labelsize=9)
    save(fig, "temperature_hour_month_heatmap.png")


def plot_precipitation(summary):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    panels = [
        ("annual_precipitation_mm", "Average annual precipitation (mm)", "{:.0f}"),
        ("wet_hour_share", "Share of hours with > 0.1 mm", "{:.0%}"),
    ]
    for ax, (column, title, fmt) in zip(axes, panels):
        values = summary[column]
        bars = ax.bar(values.index, values,
                      color=[COLORS[c] for c in values.index], width=0.6)
        for bar, value in zip(bars, values):
            ax.annotate(fmt.format(value),
                        xy=(bar.get_x() + bar.get_width() / 2, value),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=9, color=LIGHT["text"])
        ax.set_title(title, loc="left", fontsize=11, color=LIGHT["text"])
        ax.set_yticks([])
        style_axes(ax)
        ax.spines["left"].set_visible(False)
    save(fig, "precipitation_distribution.png")


def plot_correlations(df):
    corr = df[list(VARIABLES)].corr()
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING_LIGHT)
    labels = [VARIABLES[v].split(" (")[0] for v in corr.columns]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    image = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center",
                    va="center", fontsize=10, color=LIGHT["text"])
    fig.colorbar(image, ax=ax, fraction=0.046)
    ax.set_title("Correlation between weather variables (all cities)",
                 loc="left", fontsize=12, color=LIGHT["text"])
    save(fig, "weather_correlations.png")


def main():
    df = load_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("========== DATASET SUMMARY ==========")
    print(f"Records: {len(df):,}  Cities: {df['location'].nunique()}")
    print(f"Period: {df['time'].min()} to {df['time'].max()}")
    summary = city_summary(df)
    print("\n" + summary.to_string())
    summary.to_csv(SUMMARY_PATH)

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
    plot_daily_temperature(df)
    plot_monthly_temperature(df)
    plot_diurnal_cycle(df)
    plot_hour_month_heatmap(df)
    plot_precipitation(summary)
    plot_correlations(df)

    print(f"\nFigures saved to: {OUTPUT_DIR}")
    print(f"Summary saved to: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
