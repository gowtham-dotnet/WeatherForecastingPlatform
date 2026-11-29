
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
    "data_source",
    "reference_temperature_c",
    "reference_source",
    "reference_recorded_utc",
]


def record_forecast(
    city,
    model,
    input_time,
    target_time,
    predicted_temperature,
    data_source="Open-Meteo Forecast API",
):
    """Append one forecast record without inventing reference values."""

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    if LOG_PATH.exists():
        existing = pd.read_csv(LOG_PATH)

        # Preserve existing records while ensuring the current schema.
        for column in LOG_COLUMNS:
            if column not in existing.columns:
                existing[column] = None

        existing = existing[LOG_COLUMNS]
    else:
        existing = pd.DataFrame(columns=LOG_COLUMNS)

    created_utc = datetime.now(timezone.utc).isoformat()

    record = {
        "forecast_id": str(uuid.uuid4()),
        "city": str(city),
        "model": str(model),
        "forecast_created_utc": created_utc,
        "input_time_local": pd.Timestamp(input_time).isoformat(),
        "target_time_local": pd.Timestamp(target_time).isoformat(),
        "predicted_temperature_c": float(predicted_temperature),
        "data_source": str(data_source),
        "reference_temperature_c": None,
        "reference_source": None,
        "reference_recorded_utc": None,
    }

    updated = pd.concat(
        [existing, pd.DataFrame([record])],
        ignore_index=True,
    )

    updated = updated[LOG_COLUMNS]
    updated.to_csv(LOG_PATH, index=False)

    return LOG_PATH
