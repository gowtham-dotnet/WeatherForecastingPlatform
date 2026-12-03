
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "weather_multicity_2019_2024.parquet"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "weather_forecasting_features.parquet"
)

GROUP_COLUMN = "location"
TIME_COLUMN = "time"

WEATHER_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
]

# Hour of day and day of year, encoded on a circle so 23:00 is next
# to 00:00 and 31 December is next to 1 January. They depend only on
# the timestamp, so they are known in advance and cannot leak.
CALENDAR_COLUMNS = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]

# Single definition of the model inputs, shared by training, the
# evaluation scripts and the live forecast.
FEATURE_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "temperature_lag_1",
    "temperature_lag_3",
    "temperature_lag_24",
    "temperature_lag_168",
    "temperature_rolling_mean_24",
    "humidity_lag_1",
    "precipitation_lag_1",
    "wind_speed_lag_1",
    *CALENDAR_COLUMNS,
]

TARGET_COLUMN = "target_temperature_next_hour"


def add_calendar_features(df, time_column=TIME_COLUMN):
    """Add cyclic hour-of-day and day-of-year features in place."""

    times = pd.to_datetime(df[time_column])
    hour = times.dt.hour
    day_of_year = times.dt.day_of_year
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    return df


def build_features(dataframe):
    """Create leakage-aware, one-hour-ahead forecasting features."""

    df = dataframe.copy()

    df[TIME_COLUMN] = pd.to_datetime(
        df[TIME_COLUMN],
        errors="raise",
    )

    df = df.sort_values(
        [GROUP_COLUMN, TIME_COLUMN]
    ).reset_index(drop=True)

    # Each city must have only one record per timestamp.
    if df.duplicated([GROUP_COLUMN, TIME_COLUMN]).any():
        raise ValueError(
            "Duplicate city-timestamp records detected."
        )

    # Confirm chronological continuity before using row-based lags.
    time_differences = (
        df.groupby(GROUP_COLUMN, sort=False)[TIME_COLUMN]
        .diff()
        .dropna()
    )

    if not time_differences.eq(pd.Timedelta(hours=1)).all():
        raise ValueError(
            "Non-hourly intervals detected. Resolve timestamp "
            "irregularities before building lag features."
        )

    grouped = df.groupby(GROUP_COLUMN, sort=False)

    # Historical temperature features.
    for lag in [1, 3, 24, 168]:
        df[f"temperature_lag_{lag}"] = grouped[
            "temperature_2m"
        ].shift(lag)

    # The rolling mean excludes the current hour.
    df["temperature_rolling_mean_24"] = (
        df.groupby(GROUP_COLUMN, sort=False)["temperature_2m"]
        .transform(
            lambda series: series.shift(1).rolling(
                window=24,
                min_periods=24,
            ).mean()
        )
    )

    # Lagged values of the other weather variables.
    df["humidity_lag_1"] = grouped[
        "relative_humidity_2m"
    ].shift(1)

    df["precipitation_lag_1"] = grouped[
        "precipitation"
    ].shift(1)

    df["wind_speed_lag_1"] = grouped[
        "wind_speed_10m"
    ].shift(1)

    add_calendar_features(df)

    # Predict the next hour's temperature within the same city.
    df[TARGET_COLUMN] = grouped[
        "temperature_2m"
    ].shift(-1)

    feature_columns = list(FEATURE_COLUMNS)
    target_column = TARGET_COLUMN

    required_columns = feature_columns + [target_column]

    rows_before = len(df)

    # Remove rows that lack sufficient history or a next-hour target.
    df = df.dropna(subset=required_columns).copy()

    rows_removed = rows_before - len(df)

    return df, feature_columns, target_column, rows_removed


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_PATH}"
        )

    dataframe = pd.read_parquet(INPUT_PATH)

    print("========== FEATURE ENGINEERING ==========")
    print(f"Input dataset: {INPUT_PATH}")
    print(f"Input records: {len(dataframe):,}")

    featured_df, feature_columns, target_column, removed = (
        build_features(dataframe)
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    featured_df.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    print(f"\nRows removed due to insufficient history/target: {removed:,}")
    print(f"Output records: {len(featured_df):,}")
    print(f"Feature count: {len(feature_columns)}")
    print(f"Target: {target_column}")

    print("\nRecords by city:")
    print(featured_df[GROUP_COLUMN].value_counts().sort_index().to_string())

    print("\nFeature columns:")
    for column in feature_columns:
        print(f"- {column}")

    print("\nTarget preview:")
    print(
        featured_df[
            [
                TIME_COLUMN,
                GROUP_COLUMN,
                "temperature_2m",
                target_column,
            ]
        ].head(10).to_string(index=False)
    )

    print("\nMissing values in required features and target:")
    print(
        featured_df[feature_columns + [target_column]]
        .isna()
        .sum()
        .to_string()
    )

    print(f"\nSaved feature dataset: {OUTPUT_PATH}")
    print("Feature engineering completed.")


if __name__ == "__main__":
    main()
