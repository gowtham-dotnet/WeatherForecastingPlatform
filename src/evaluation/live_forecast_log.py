from datetime import datetime, timezone
from pathlib import Path
import uuid

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_PATH = PROJECT_ROOT / "reports" / "live_forecast_log.csv"

LOG_COLUMNS = [
    "forecast_id",
    "city",
    "model",
    "forecast_created_utc",
    "input_time_local",
    "target_time_local",
    "predicted_temperature_c",
    # Temperature at the input hour: lets the live log score a
    # persistence baseline on exactly the same target hours.
    "input_temperature_c",
    "data_source",
    # Identifies the trained models that made the forecast, so accuracy
    # is never mixed across retrained model versions.
    "model_version",
    # Reference 1: Open-Meteo archive (reanalysis, ~0.1 °C precision).
    "reference_temperature_c",
    "reference_source",
    "reference_recorded_utc",
    # Reference 2: Met Éireann station observation (whole degrees).
    "met_eireann_temperature_c",
    "met_eireann_station",
    "met_eireann_status",
    "met_eireann_recorded_utc",
]


NUMERIC_COLUMNS = {
    "predicted_temperature_c",
    "input_temperature_c",
    "reference_temperature_c",
    "met_eireann_temperature_c",
}


def load_log():
    """Read the log, adding any columns missing from older versions."""

    if not LOG_PATH.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)

    log = pd.read_csv(LOG_PATH)
    for column in LOG_COLUMNS:
        if column not in log.columns:
            log[column] = None

    # Fix dtypes explicitly: an all-empty text column would otherwise
    # be read as float and reject status strings.
    for column in LOG_COLUMNS:
        if column in NUMERIC_COLUMNS:
            log[column] = pd.to_numeric(log[column], errors="coerce")
        else:
            log[column] = log[column].astype(object)
    return log[LOG_COLUMNS]


def save_log(log):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log[LOG_COLUMNS].to_csv(LOG_PATH, index=False)


def record_forecast(
    city,
    model,
    input_time,
    target_time,
    predicted_temperature,
    data_source="Open-Meteo Forecast API",
    input_temperature=None,
    skip_duplicates=False,
    model_version=None,
):
    """
    Append one forecast record without inventing reference values.

    With skip_duplicates, a forecast for the same city, model and
    target hour that is already logged is not written again; returns
    False in that case.
    """

    existing = load_log()
    target_iso = pd.Timestamp(target_time).isoformat()

    if skip_duplicates and not existing.empty:
        duplicate = (
            (existing["city"] == str(city))
            & (existing["model"] == str(model))
            & (existing["target_time_local"] == target_iso)
        )
        if duplicate.any():
            return False

    record = {
        "forecast_id": str(uuid.uuid4()),
        "city": str(city),
        "model": str(model),
        "forecast_created_utc": datetime.now(timezone.utc).isoformat(),
        "input_time_local": pd.Timestamp(input_time).isoformat(),
        "target_time_local": target_iso,
        "predicted_temperature_c": float(predicted_temperature),
        "input_temperature_c": (
            None if input_temperature is None else float(input_temperature)
        ),
        "data_source": str(data_source),
        "model_version": model_version,
    }

    new_row = pd.DataFrame([record]).reindex(columns=LOG_COLUMNS)
    updated = (
        new_row if existing.empty
        else pd.concat([existing, new_row], ignore_index=True)
    )
    save_log(updated)
    return True
