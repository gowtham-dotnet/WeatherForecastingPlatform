"""
Download historical hourly weather data for multiple Irish cities.

Existing datasets are preserved. New downloads are written to:
data/raw/multi_city/
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "multi_city"

BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Request a named model so future downloads are reproducible: the API
# default ("best_match") has changed over time. The frozen snapshot in
# data/snapshot/ predates this setting (see data/snapshot/SNAPSHOT.json).
WEATHER_MODEL = "ecmwf_ifs"

START_DATE = "2019-01-01"
END_DATE = "2024-12-31"

WEATHER_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
]

LOCATIONS = {
    "Dublin": {
        "latitude": 53.3498,
        "longitude": -6.2603,
    },
    "Cork": {
        "latitude": 51.8985,
        "longitude": -8.4756,
    },
    "Galway": {
        "latitude": 53.2707,
        "longitude": -9.0568,
    },
    "Limerick": {
        "latitude": 52.6638,
        "longitude": -8.6267,
    },
}


def download_city_weather(
    session: requests.Session,
    city: str,
    coordinates: dict,
) -> pd.DataFrame:
    """Download hourly historical weather data for one city."""

    params = {
        "latitude": coordinates["latitude"],
        "longitude": coordinates["longitude"],
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join(WEATHER_VARIABLES),
        "timezone": "Europe/Dublin",
        "models": WEATHER_MODEL,
    }

    print(f"\nDownloading {city}...")
    print(f"Period: {START_DATE} to {END_DATE}")

    response = session.get(
        BASE_URL,
        params=params,
        timeout=120,
    )

    response.raise_for_status()
    payload = response.json()

    if "hourly" not in payload:
        raise ValueError(
            f"{city}: API response does not contain hourly data."
        )

    hourly_data = payload["hourly"]

    if "time" not in hourly_data:
        raise ValueError(
            f"{city}: API response does not contain timestamps."
        )

    df = pd.DataFrame(hourly_data)

    expected_columns = [
        "time",
        *WEATHER_VARIABLES,
    ]

    missing_columns = [
        column
        for column in expected_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{city}: Missing columns {missing_columns}"
        )

    if df.empty:
        raise ValueError(
            f"{city}: API returned no weather records."
        )

    df["time"] = pd.to_datetime(
        df["time"],
        errors="raise",
    )

    df.insert(1, "location", city)

    for column in WEATHER_VARIABLES:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    if df["time"].duplicated().any():
        raise ValueError(
            f"{city}: Duplicate timestamps were returned."
        )

    df = df.sort_values("time").reset_index(drop=True)

    print(f"Records downloaded: {len(df):,}")
    print(f"First timestamp: {df['time'].min()}")
    print(f"Last timestamp: {df['time'].max()}")
    print(f"Missing values:\n{df.isna().sum().to_string()}")

    return df


def save_city_data(
    city: str,
    df: pd.DataFrame,
) -> Path:
    """Save one city's raw downloaded data."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = f"{city.lower()}_weather_2019_2024.csv"
    output_path = OUTPUT_DIR / filename

    df.to_csv(
        output_path,
        index=False,
    )

    print(f"Saved: {output_path}")

    return output_path


def main() -> None:
    """Download data and write a collection manifest."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = {
        "source": BASE_URL,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "timezone": "Europe/Dublin",
        "variables": WEATHER_VARIABLES,
        "model": WEATHER_MODEL,
        "collection_started_utc": (
            datetime.now(timezone.utc).isoformat()
        ),
        "cities": {},
    }

    failures = []

    with requests.Session() as session:
        session.headers.update(
            {
                "User-Agent": (
                    "WeatherForecastingDissertation/0.1 "
                    "(academic project)"
                )
            }
        )

        for index, (city, coordinates) in enumerate(
            LOCATIONS.items()
        ):
            # A short pause between requests avoids unnecessary
            # rapid calls to the external service.
            if index > 0:
                time.sleep(1)

            try:
                df = download_city_weather(
                    session,
                    city,
                    coordinates,
                )

                path = save_city_data(city, df)

                manifest["cities"][city] = {
                    "status": "success",
                    "file": path.name,
                    "records": len(df),
                    "first_timestamp": (
                        df["time"].min().isoformat()
                    ),
                    "last_timestamp": (
                        df["time"].max().isoformat()
                    ),
                    "missing_values": {
                        column: int(count)
                        for column, count
                        in df.isna().sum().items()
                    },
                }

            except (
                requests.RequestException,
                ValueError,
                KeyError,
            ) as exc:
                message = str(exc)

                print(f"FAILED: {city}: {message}")

                failures.append(city)

                manifest["cities"][city] = {
                    "status": "failed",
                    "error": message,
                }

    manifest["collection_finished_utc"] = (
        datetime.now(timezone.utc).isoformat()
    )

    manifest["overall_status"] = (
        "partial_failure" if failures else "success"
    )

    manifest_path = OUTPUT_DIR / "manifest.json"

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n========== COLLECTION SUMMARY ==========")

    for city, result in manifest["cities"].items():
        print(
            f"{city}: {result['status']}"
            + (
                f" — {result['records']:,} records"
                if "records" in result
                else ""
            )
        )

    print(f"\nManifest saved to: {manifest_path}")

    if failures:
        raise RuntimeError(
            "Some city downloads failed: "
            + ", ".join(failures)
            + ". Review the errors and manifest before retrying."
        )

    print("\nAll four city downloads completed successfully.")


if __name__ == "__main__":
    main()