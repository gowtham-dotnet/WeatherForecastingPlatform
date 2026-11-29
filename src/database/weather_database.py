
from pathlib import Path
import sqlite3

import pandas as pd


# --------------------------------------------------
# Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "weather_multicity_2019_2024.parquet"
)

DB_PATH = PROJECT_ROOT / "data" / "database" / "weather.db"

COLUMNS = [
    "time",
    "location",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
]


def create_table(connection):
    """Create the observations table if it does not exist."""

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS weather_observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            observation_time TEXT NOT NULL,
            location TEXT NOT NULL,
            temperature_2m REAL,
            relative_humidity_2m REAL,
            precipitation REAL,
            wind_speed_10m REAL,
            UNIQUE (observation_time, location)
        )
        """
    )


def import_weather_data(connection, dataframe):
    """Insert or update weather observations in batches."""

    insert_sql = """
        INSERT INTO weather_observations (
            observation_time,
            location,
            temperature_2m,
            relative_humidity_2m,
            precipitation,
            wind_speed_10m
        )
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(observation_time, location)
        DO UPDATE SET
            temperature_2m = excluded.temperature_2m,
            relative_humidity_2m = excluded.relative_humidity_2m,
            precipitation = excluded.precipitation,
            wind_speed_10m = excluded.wind_speed_10m
    """

    records = []

    for row in dataframe.itertuples(index=False, name=None):
        timestamp, location, temperature, humidity, rain, wind = row

        records.append(
            (
                timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                str(location),
                float(temperature),
                float(humidity),
                float(rain),
                float(wind),
            )
        )

    batch_size = 5000

    for start in range(0, len(records), batch_size):
        connection.executemany(
            insert_sql,
            records[start : start + batch_size],
        )


def main():
    """Load the combined dataset and verify the SQLite database."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Combined dataset not found: {DATA_PATH}"
        )

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    dataframe = pd.read_parquet(DATA_PATH)

    missing_columns = set(COLUMNS) - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Dataset is missing columns: {sorted(missing_columns)}"
        )

    dataframe = dataframe[COLUMNS].copy()
    dataframe["time"] = pd.to_datetime(
        dataframe["time"],
        errors="raise",
    )

    if dataframe[COLUMNS].isna().any().any():
        raise ValueError(
            "Dataset contains missing values. "
            "Resolve them before importing."
        )

    if dataframe.duplicated(["time", "location"]).any():
        raise ValueError(
            "Duplicate timestamp-location records found."
        )

    print(f"Source file: {DATA_PATH}")
    print(f"Source records: {len(dataframe):,}")

    with sqlite3.connect(DB_PATH) as connection:
        create_table(connection)

        # A transaction ensures that a failed import can roll back.
        with connection:
            import_weather_data(connection, dataframe)

        total = connection.execute(
            "SELECT COUNT(*) FROM weather_observations"
        ).fetchone()[0]

        city_counts = connection.execute(
            """
            SELECT location, COUNT(*)
            FROM weather_observations
            GROUP BY location
            ORDER BY location
            """
        ).fetchall()

        duplicates = connection.execute(
            """
            SELECT COUNT(*)
            FROM (
                SELECT observation_time, location
                FROM weather_observations
                GROUP BY observation_time, location
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]

        date_range = connection.execute(
            """
            SELECT MIN(observation_time), MAX(observation_time)
            FROM weather_observations
            """
        ).fetchone()

        monthly_summary = connection.execute(
            """
            SELECT
                substr(observation_time, 1, 7) AS month,
                location,
                ROUND(AVG(temperature_2m), 2) AS average_temperature,
                ROUND(AVG(relative_humidity_2m), 2) AS average_humidity,
                ROUND(SUM(precipitation), 2) AS total_precipitation,
                ROUND(AVG(wind_speed_10m), 2) AS average_wind_speed
            FROM weather_observations
            GROUP BY month, location
            ORDER BY month, location
            LIMIT 16
            """
        ).fetchall()

    print("\n========== DATABASE VERIFICATION ==========")
    print(f"Database: {DB_PATH}")
    print(f"Total records: {total:,}")
    print(f"Duplicate city-timestamp groups: {duplicates}")
    print(f"Date range: {date_range[0]} to {date_range[1]}")

    print("\nRecords by city:")
    for city, count in city_counts:
        print(f"{city}: {count:,}")

    print("\nSample monthly SQL results:")
    for row in monthly_summary:
        print(row)

    print("\nDatabase import and verification finished.")


if __name__ == "__main__":
    main()
