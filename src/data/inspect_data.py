"""Inspect and profile the raw historical weather dataset."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "dublin_weather_raw.csv"


def inspect_dataset() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH, parse_dates=["time"])

    print("\n========== DATASET OVERVIEW ==========")

    print(f"\nFile: {DATA_PATH}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nDate range:")
    print("Start:", df["time"].min())
    print("End:", df["time"].max())

    print("\nDuplicate timestamps:")
    print(df["time"].duplicated().sum())

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nStatistical summary:")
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

    print("\nUnique locations:")
    print(df["location"].unique())

    print("\nFirst five rows:")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    inspect_dataset()