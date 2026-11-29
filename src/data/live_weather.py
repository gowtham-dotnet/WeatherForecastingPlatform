
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests


CITIES = {
    "Dublin": {"latitude": 53.3498, "longitude": -6.2603},
    "Cork": {"latitude": 51.8985, "longitude": -8.4756},
    "Galway": {"latitude": 53.2707, "longitude": -9.0568},
    "Limerick": {"latitude": 52.6638, "longitude": -8.6267},
}

TIMEZONE = "Europe/Dublin"

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
]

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
]


def fetch_hourly_weather(city: str) -> pd.DataFrame:
    """Fetch recent hourly weather data for a supported Irish city."""

    if city not in CITIES:
        raise ValueError(f"Unsupported city: {city}")

    params = {
        **CITIES[city],
        "hourly": ",".join(HOURLY_VARIABLES),
        "past_days": 7,
        "forecast_days": 2,
        "timezone": TIMEZONE,
    }

    response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params=params,
        timeout=30,
    )
    response.raise_for_status()

    payload = response.json()

    if "hourly" not in payload:
        raise ValueError("The weather API returned no hourly data.")

    hourly = payload["hourly"]

    data = pd.DataFrame({
        "time": pd.to_datetime(hourly["time"]),
        **{
            column: hourly[column]
            for column in HOURLY_VARIABLES
        },
    })

    data["location"] = city
    data = data.sort_values("time").reset_index(drop=True)

    if data.empty:
        raise ValueError("The API returned an empty hourly dataset.")

    if data["time"].duplicated().any():
        raise ValueError("Duplicate hourly timestamps returned by API.")

    gaps = data["time"].diff().dropna()
    if not gaps.eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Hourly API data contains timestamp gaps.")

    if data[HOURLY_VARIABLES].isna().any().any():
        raise ValueError("Hourly API data contains missing weather values.")

    return data


def build_latest_features(hourly_data: pd.DataFrame) -> pd.DataFrame:
    """Build the exact 12 model features for the latest completed hour."""

    df = hourly_data.sort_values("time").copy()
    df = df.reset_index(drop=True)

    if len(df) < 169:
        raise ValueError(
            "At least 169 hourly records are required for the "
            "168-hour lag and rolling features."
        )

    temperature = df["temperature_2m"]

    # Match src/features/build_features.py exactly.
    df["temperature_lag_1"] = temperature.shift(1)
    df["temperature_lag_3"] = temperature.shift(3)
    df["temperature_lag_24"] = temperature.shift(24)
    df["temperature_lag_168"] = temperature.shift(168)

    df["temperature_rolling_mean_24"] = (
        temperature.shift(1).rolling(
            window=24,
            min_periods=24,
        ).mean()
    )

    df["humidity_lag_1"] = (
        df["relative_humidity_2m"].shift(1)
    )
    df["precipitation_lag_1"] = (
        df["precipitation"].shift(1)
    )
    df["wind_speed_lag_1"] = (
        df["wind_speed_10m"].shift(1)
    )

    # Use the latest hourly record that has already started.
    now = datetime.now(ZoneInfo(TIMEZONE)).replace(tzinfo=None)
    eligible = df.loc[df["time"] <= now]

    if eligible.empty:
        raise ValueError("No eligible hourly record is available yet.")

    latest = eligible.iloc[[-1]]

    features = latest[FEATURE_COLUMNS].copy()

    if features.isna().any().any():
        raise ValueError("The latest model feature row is incomplete.")

    return features.reset_index(drop=True)
