"""Validate and clean the historical weather dataset."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "dublin_weather_raw.csv"
)

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DATA_PATH = (
    PROCESSED_DATA_DIR
    / "dublin_weather_cleaned.parquet"
)


NUMERIC_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
]


def load_data() -> pd.DataFrame:
    """Load the original dataset without modifying the raw file."""

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATA_PATH}"
        )

    df = pd.read_csv(
        RAW_DATA_PATH,
        parse_dates=["time"],
    )

    return df


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Check the structure and basic validity of the dataset."""

    print("\n========== INITIAL VALIDATION ==========")

    required_columns = [
        "time",
        "location",
        *NUMERIC_COLUMNS,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns are missing: {missing_columns}"
        )

    df = df.copy()

    # Ensure timestamps and numerical values use appropriate types.
    df["time"] = pd.to_datetime(
        df["time"],
        errors="coerce",
    )

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    print(f"Original row count: {len(df):,}")

    print("\nMissing values:")
    print(df.isna().sum())

    print(
        "\nDuplicate timestamps:",
        df["time"].duplicated().sum(),
    )

    print(
        "Duplicate timestamp/location pairs:",
        df.duplicated(
            subset=["time", "location"]
        ).sum(),
    )

    # Report suspicious values rather than deleting them automatically.
    print("\nPotentially invalid values:")

    checks = {
        "temperature_2m": (
            (df["temperature_2m"] < -90)
            | (df["temperature_2m"] > 60)
        ),
        "relative_humidity_2m": (
            (df["relative_humidity_2m"] < 0)
            | (df["relative_humidity_2m"] > 100)
        ),
        "precipitation": (
            df["precipitation"] < 0
        ),
        "wind_speed_10m": (
            df["wind_speed_10m"] < 0
        ),
    }

    for column, condition in checks.items():
        print(
            f"{column}: "
            f"{int(condition.fillna(False).sum())}"
        )

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply documented, conservative cleaning rules."""

    print("\n========== CLEANING DATA ==========")

    original_rows = len(df)

    # Remove records without a valid timestamp or location.
    df = df.dropna(
        subset=["time", "location"]
    ).copy()

    # A repeated timestamp for the same location is a duplicate
    # candidate. Keep the first occurrence, but report the count.
    duplicate_count = df.duplicated(
        subset=["time", "location"]
    ).sum()

    if duplicate_count:
        print(
            f"Removing {duplicate_count} duplicate "
            "timestamp/location records."
        )

        df = df.drop_duplicates(
            subset=["time", "location"],
            keep="first",
        )

    # Convert physically invalid values to missing values.
    # Do not remove plausible extreme weather observations.
    df.loc[
        ~df["temperature_2m"].between(-90, 60),
        "temperature_2m",
    ] = float("nan")

    df.loc[
        ~df["relative_humidity_2m"].between(0, 100),
        "relative_humidity_2m",
    ] = float("nan")

    df.loc[
        df["precipitation"] < 0,
        "precipitation",
    ] = float("nan")

    df.loc[
        df["wind_speed_10m"] < 0,
        "wind_speed_10m",
    ] = float("nan")

    # Sort observations chronologically.
    df = df.sort_values(
        ["location", "time"]
    ).reset_index(drop=True)

    print(f"Rows before cleaning: {original_rows:,}")
    print(f"Rows after cleaning: {len(df):,}")
    print("\nRemaining missing values:")
    print(df.isna().sum())

    return df


def check_hourly_gaps(df: pd.DataFrame) -> None:
    """Report missing hourly timestamps without inventing records."""

    print("\n========== HOURLY COVERAGE ==========")

    for location, group in df.groupby("location"):
        timestamps = (
            group["time"]
            .dropna()
            .sort_values()
        )

        if timestamps.empty:
            print(f"{location}: no valid timestamps.")
            continue

        expected = pd.date_range(
            start=timestamps.min(),
            end=timestamps.max(),
            freq="h",
        )

        missing_timestamps = expected.difference(
            pd.DatetimeIndex(timestamps)
        )

        print(f"Location: {location}")
        print(f"Observed timestamps: {len(timestamps):,}")
        print(f"Expected hourly timestamps: {len(expected):,}")
        print(
            "Missing hourly timestamps:",
            len(missing_timestamps),
        )


def save_processed_data(df: pd.DataFrame) -> None:
    """Save the cleaned dataset separately from the raw data."""

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_parquet(
        PROCESSED_DATA_PATH,
        index=False,
    )

    print(
        f"\nCleaned dataset saved to:\n"
        f"{PROCESSED_DATA_PATH}"
    )


def main() -> None:
    df = load_data()

    df = validate_data(df)

    check_hourly_gaps(df)

    df = clean_data(df)

    save_processed_data(df)

    print("\nData-cleaning pipeline completed successfully.")


if __name__ == "__main__":
    main()