"""Exploratory analysis of historical Dublin weather."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "dublin_weather_cleaned.parquet"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures"


def load_data() -> pd.DataFrame:
    """Load cleaned weather observations."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATA_PATH}"
        )

    df = pd.read_parquet(DATA_PATH)

    df["time"] = pd.to_datetime(df["time"])

    df = df.sort_values("time").reset_index(drop=True)

    return df


def analyse_data(df: pd.DataFrame) -> None:
    """Print summary statistics and examine weather patterns."""

    print("\n========== DATASET SUMMARY ==========")

    print(f"Total records: {len(df):,}")

    print(
        f"Date range: {df['time'].min()} "
        f"to {df['time'].max()}"
    )

    print("\nNumerical summary:")

    print(
        df[
            [
                "temperature_2m",
                "relative_humidity_2m",
                "precipitation",
                "wind_speed_10m",
            ]
        ].describe().round(2)
    )

    df["month"] = df["time"].dt.month

    monthly = (
        df.groupby("month")
        .agg(
            average_temperature=("temperature_2m", "mean"),
            average_humidity=("relative_humidity_2m", "mean"),
            total_precipitation=("precipitation", "sum"),
            average_wind_speed=("wind_speed_10m", "mean"),
        )
        .round(2)
    )

    print("\nMonthly weather summary:")

    print(monthly.to_string())

    print("\nCorrelation matrix:")

    print(
        df[
            [
                "temperature_2m",
                "relative_humidity_2m",
                "precipitation",
                "wind_speed_10m",
            ]
        ]
        .corr()
        .round(3)
    )


def create_visualisations(df: pd.DataFrame) -> None:
    """Generate charts for the research analysis."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    sns.set_theme(style="whitegrid")

    # 1. Hourly temperature throughout the year.
    plt.figure(figsize=(14, 5))

    plt.plot(
        df["time"],
        df["temperature_2m"],
        linewidth=0.7,
    )

    plt.title("Hourly Temperature in Dublin — 2024")
    plt.xlabel("Date")
    plt.ylabel("Temperature (°C)")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "hourly_temperature.png",
        dpi=150,
    )

    plt.close()

    # 2. Average temperature by month.
    monthly_temperature = (
        df.groupby(df["time"].dt.month)["temperature_2m"]
        .mean()
    )

    plt.figure(figsize=(10, 5))

    monthly_temperature.plot(kind="bar")

    plt.title("Average Monthly Temperature in Dublin — 2024")
    plt.xlabel("Month")
    plt.ylabel("Average temperature (°C)")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "monthly_temperature.png",
        dpi=150,
    )

    plt.close()

    # 3. Distribution of hourly precipitation.
    plt.figure(figsize=(10, 5))

    sns.histplot(
        data=df,
        x="precipitation",
        bins=30,
    )

    plt.title("Hourly Precipitation Distribution")
    plt.xlabel("Precipitation (mm)")
    plt.ylabel("Number of observations")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "precipitation_distribution.png",
        dpi=150,
    )

    plt.close()

    # 4. Relationships between weather variables.
    variables = [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "wind_speed_10m",
    ]

    correlation = df[variables].corr()

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
    )

    plt.title("Weather Variable Correlations")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "weather_correlations.png",
        dpi=150,
    )

    plt.close()

    print(f"\nCharts saved to: {OUTPUT_DIR}")


def main() -> None:
    df = load_data()

    analyse_data(df)

    create_visualisations(df)


if __name__ == "__main__":
    main()