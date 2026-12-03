from pathlib import Path

import argparse

import pandas as pd

from src.data.snapshot import processed_is_snapshot


# --------------------------------------------------
# 1. Project paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "multi_city"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CITIES = ["Dublin", "Cork", "Galway", "Limerick"]

EXPECTED_COLUMNS = [
    "time",
    "location",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
]

NUMERIC_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
]


def load_city_data(city):
    """Load and validate the basic structure of one city's CSV."""

    file_path = RAW_DIR / f"{city.lower()}_weather_2019_2024.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing dataset for {city}: {file_path}"
        )

    df = pd.read_csv(file_path)

    missing_columns = set(EXPECTED_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{city} is missing columns: {sorted(missing_columns)}"
        )

    # Keep only the columns expected by this pipeline.
    df = df[EXPECTED_COLUMNS].copy()

    # Parse timestamps and numeric measurements.
    df["time"] = pd.to_datetime(df["time"], errors="coerce")

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # Ensure the location label matches the source file.
    df["location"] = city

    return df


def report_city_quality(city, df):
    """Print data-quality checks for an individual city."""

    print(f"\n{'=' * 60}")
    print(f"DATA QUALITY REPORT: {city.upper()}")
    print(f"{'=' * 60}")

    print(f"Total rows: {len(df):,}")
    print(f"Columns: {list(df.columns)}")

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    print(df.isna().sum().to_string())

    print("\nDuplicate timestamps:")
    print(df["time"].duplicated().sum())

    print("\nDuplicate timestamp-location combinations:")
    print(
        df.duplicated(subset=["time", "location"]).sum()
    )

    print("\nDate range:")
    print(f"First: {df['time'].min()}")
    print(f"Last:  {df['time'].max()}")

    print("\nHourly timestamp gaps or irregular intervals:")

    timestamps = (
        df["time"]
        .dropna()
        .sort_values()
        .drop_duplicates()
    )

    intervals = timestamps.diff().dropna()

    if intervals.empty:
        print("Not enough timestamps to check intervals.")
    else:
        print("Interval counts:")
        print(intervals.value_counts().head(10).to_string())

        non_hourly = (intervals != pd.Timedelta(hours=1)).sum()

        print(f"Intervals other than one hour: {non_hourly:,}")

    print("\nBasic physical-range checks:")

    checks = {
        "temperature_2m": (
            df["temperature_2m"].between(-50, 60)
        ),
        "relative_humidity_2m": (
            df["relative_humidity_2m"].between(0, 100)
        ),
        "precipitation": (
            df["precipitation"].ge(0)
        ),
        "wind_speed_10m": (
            df["wind_speed_10m"].ge(0)
        ),
    }

    for column, valid_mask in checks.items():
        invalid_count = (
            df[column].notna() & ~valid_mask
        ).sum()

        print(f"{column}: {invalid_count:,} invalid values")


def main():
    """Load, inspect, combine, and save all four city datasets."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--overwrite-snapshot",
        action="store_true",
        help=(
            "Replace data/processed even if it holds the frozen snapshot "
            "used for the reported results."
        ),
    )
    args = parser.parse_args()

    print("MULTI-CITY WEATHER DATA VALIDATION")
    print(f"Raw data directory: {RAW_DIR}")

    city_dataframes = []

    for city in CITIES:
        df = load_city_data(city)

        report_city_quality(city, df)

        city_dataframes.append(df)

    # Combine data without deleting the original CSV files.
    combined_df = pd.concat(
        city_dataframes,
        ignore_index=True,
    )

    print(f"\n{'=' * 60}")
    print("COMBINED DATASET SUMMARY")
    print(f"{'=' * 60}")

    print(f"Total records: {len(combined_df):,}")

    print("\nRecords by city:")
    print(combined_df["location"].value_counts().to_string())

    print("\nOverall missing values:")
    print(combined_df.isna().sum().to_string())

    print("\nDuplicate timestamp-location combinations:")
    print(
        combined_df.duplicated(
            subset=["time", "location"]
        ).sum()
    )

    print("\nOverall date range:")
    print(f"First: {combined_df['time'].min()}")
    print(f"Last:  {combined_df['time'].max()}")

    # Sort for reproducibility and later time-series processing.
    combined_df = combined_df.sort_values(
        ["location", "time"]
    ).reset_index(drop=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        PROCESSED_DIR / "weather_multicity_2019_2024.parquet"
    )

    # Never silently replace the dataset behind the reported results:
    # a fresh download differs because Open-Meteo's models change.
    if processed_is_snapshot() and not args.overwrite_snapshot:
        output_path = (
            PROCESSED_DIR / "weather_multicity_2019_2024_redownload.parquet"
        )
        print(
            "\nNOTE: data/processed holds the frozen snapshot used for the "
            "reported results, so the new data is saved separately. Use "
            "--overwrite-snapshot to replace it."
        )

    combined_df.to_parquet(
        output_path,
        index=False,
    )

    print(f"\nCombined dataset saved to:\n{output_path}")

    print("\nValidation script finished.")
    print(
        "Review the quality report before treating "
        "the dataset as ready for modelling."
    )


if __name__ == "__main__":
    main()