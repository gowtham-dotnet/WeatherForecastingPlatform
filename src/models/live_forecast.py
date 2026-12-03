"""
One-hour-ahead live forecasts, shared by the dashboard and the
scheduled live cycle so both produce identical predictions.
"""

from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib

import joblib
import pandas as pd

from src.data.live_weather import (
    TIMEZONE,
    build_latest_features,
    fetch_hourly_weather,
)
from src.features.build_features import FEATURE_COLUMNS
from src.models.train_models import MODEL_DIR, MODEL_FILES

METADATA_PATH = MODEL_DIR / "model_metadata.json"

PLAUSIBLE_RANGE_C = (-80, 65)


@dataclass
class LiveForecast:
    city: str
    input_time: pd.Timestamp
    target_time: pd.Timestamp
    input_temperature: float
    predictions: dict          # model name -> °C
    model_version: str
    hourly_data: pd.DataFrame  # API data up to and including input hour
    upcoming: pd.DataFrame     # API rows after the input hour


def current_model_version():
    """Short hash of the saved model metadata (changes on retraining)."""

    if not METADATA_PATH.exists():
        return None
    return hashlib.sha256(METADATA_PATH.read_bytes()).hexdigest()[:10]


def load_models():
    """Load every saved model that exists, keyed by display name."""

    return {
        name: joblib.load(MODEL_DIR / file_name)
        for name, file_name in MODEL_FILES.items()
        if (MODEL_DIR / file_name).exists()
    }


def forecast_city(city, models):
    """Fetch recent hourly data and predict the next hour with every model."""

    if not models:
        raise ValueError("No saved forecasting models were found.")

    live_data = fetch_hourly_weather(city)
    now_local = datetime.now(ZoneInfo(TIMEZONE)).replace(tzinfo=None)
    current_hour = pd.Timestamp(now_local).floor("h")

    eligible = live_data.loc[live_data["time"] <= current_hour].copy()
    if eligible.empty:
        raise ValueError("No eligible hourly weather record was returned.")

    features = build_latest_features(eligible)
    if len(features) != 1:
        raise ValueError(
            f"Expected one live feature row, received {len(features)}."
        )
    features = features[FEATURE_COLUMNS]
    if features.isna().any().any():
        raise ValueError("The live feature row contains missing values.")

    predictions = {}
    for name, model in models.items():
        value = float(model.predict(features)[0])
        low, high = PLAUSIBLE_RANGE_C
        if not low <= value <= high:
            raise ValueError(f"{name} returned implausible {value:.2f} °C")
        predictions[name] = value

    input_time = pd.Timestamp(eligible["time"].max())
    return LiveForecast(
        city=city,
        input_time=input_time,
        target_time=input_time + pd.Timedelta(hours=1),
        input_temperature=float(eligible["temperature_2m"].iloc[-1]),
        predictions=predictions,
        model_version=current_model_version(),
        hourly_data=eligible,
        upcoming=live_data.loc[live_data["time"] > current_hour].copy(),
    )
