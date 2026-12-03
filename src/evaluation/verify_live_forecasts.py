"""
Match logged live forecasts with what actually happened.

Two references are filled in for each forecast:
1. Met Éireann station observation (independent measurement; whole
   degrees; only today and yesterday are available, so run this at
   least daily).
2. Open-Meteo archive value (reanalysis estimate; same source family
   as the training data; usually available after a few days).

Accuracy is reported separately for each reference, for every model
and for a persistence baseline (temperature at the input hour), using
only forecasts that have that reference.
"""

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from src.data.met_eireann import (
    STATION_LABELS,
    day_label,
    fetch_observations,
)
from src.models.live_forecast import current_model_version
from src.evaluation.live_forecast_log import (
    LOG_PATH,
    PROJECT_ROOT,
    load_log,
    save_log,
)

RESULTS_PATH = PROJECT_ROOT / "reports" / "live_forecast_evaluation.csv"

TIMEZONE = "Europe/Dublin"
ARCHIVE_API_URL = "https://archive-api.open-meteo.com/v1/archive"

CITIES = {
    "Dublin": {"latitude": 53.3498, "longitude": -6.2603},
    "Cork": {"latitude": 51.8985, "longitude": -8.4756},
    "Galway": {"latitude": 53.2707, "longitude": -9.0568},
    "Limerick": {"latitude": 52.6638, "longitude": -8.6267},
}

OPEN_METEO_SOURCE = (
    "Open-Meteo Archive API; historical reanalysis/reference data"
)
REFERENCES = {
    "Met Éireann station": "met_eireann_temperature_c",
    "Open-Meteo archive": "reference_temperature_c",
}
PERSISTENCE = "Persistence baseline"


def now_local():
    return datetime.now(ZoneInfo(TIMEZONE)).replace(tzinfo=None)


def utc_now_iso():
    return datetime.now(ZoneInfo("UTC")).isoformat()


# --------------------------------------------------
# Reference 1: Open-Meteo archive
# --------------------------------------------------

def fetch_reference_temperature(city, target_time, cache):
    """
    Open-Meteo archive temperature for the exact target hour.
    Returns (value, None) or (None, reason). Never substitutes a
    different hour.
    """

    if city not in CITIES:
        raise ValueError(f"Unsupported city: {city}")

    target_time = pd.Timestamp(target_time)
    if target_time.tzinfo is not None:
        target_time = target_time.tz_localize(None)

    if target_time > pd.Timestamp(now_local()):
        return None, "Target hour is still in the future."

    key = (city, target_time.date())
    if key not in cache:
        response = requests.get(
            ARCHIVE_API_URL,
            params={
                **CITIES[city],
                "start_date": target_time.strftime("%Y-%m-%d"),
                "end_date": target_time.strftime("%Y-%m-%d"),
                "hourly": "temperature_2m",
                "timezone": TIMEZONE,
            },
            timeout=30,
        )
        response.raise_for_status()
        hourly = response.json().get("hourly") or {}
        cache[key] = pd.DataFrame({
            "time": pd.to_datetime(hourly.get("time", [])),
            "temperature_2m": hourly.get("temperature_2m", []),
        })

    matches = cache[key].loc[
        cache[key]["time"] == target_time, "temperature_2m"
    ]
    if matches.empty or pd.isna(matches.iloc[0]):
        return None, "Archive value not available yet."
    return float(matches.iloc[0]), None


# --------------------------------------------------
# Reference 2: Met Éireann observation
# --------------------------------------------------

def fetch_station_temperature(city, target_time, cache):
    """
    Met Éireann observation for the exact target hour.
    Returns (value, status). value is None when not (yet) available.
    """

    target_time = pd.Timestamp(target_time)
    if target_time > pd.Timestamp(now_local()):
        return None, "pending: target hour in the future"

    day = day_label(target_time)
    if day is None:
        return None, "unavailable: older than the 2-day observation window"

    key = (city, day)
    if key not in cache:
        cache[key] = fetch_observations(city, day)

    matches = cache[key].loc[
        cache[key]["time"] == target_time, "temperature_c"
    ]
    if matches.empty:
        return None, "pending: observation not published yet"
    return float(matches.iloc[0]), "matched"


# --------------------------------------------------
# Accuracy summary
# --------------------------------------------------

def summarise(log, model_version=None):
    """
    MAE/RMSE/bias per reference and model, plus persistence.

    With model_version, only forecasts made by that version of the
    trained models are scored (older versions are kept in the log).
    """

    log = log.copy()
    if model_version is not None:
        log = log[log["model_version"] == model_version]
    for column in [
        "predicted_temperature_c",
        "input_temperature_c",
        *REFERENCES.values(),
    ]:
        log[column] = pd.to_numeric(log[column], errors="coerce")

    rows = []
    for reference_name, column in REFERENCES.items():
        matched = log.dropna(subset=[column, "predicted_temperature_c"])
        if matched.empty:
            continue

        groups = list(matched.groupby("model"))

        # Persistence: one prediction per city and target hour.
        persistence = (
            matched.dropna(subset=["input_temperature_c"])
            .drop_duplicates(["city", "target_time_local"])
            .assign(
                model=PERSISTENCE,
                predicted_temperature_c=lambda d: d["input_temperature_c"],
            )
        )
        if not persistence.empty:
            groups.append((PERSISTENCE, persistence))

        for model_name, rows_for_model in groups:
            error = (
                rows_for_model["predicted_temperature_c"]
                - rows_for_model[column]
            )
            rows.append({
                "reference": reference_name,
                "model": model_name,
                "matched_forecasts": len(rows_for_model),
                "cities": rows_for_model["city"].nunique(),
                "MAE_C": float(error.abs().mean()),
                "RMSE_C": float(np.sqrt((error ** 2).mean())),
                "bias_C": float(error.mean()),
                "first_target": rows_for_model["target_time_local"].min(),
                "last_target": rows_for_model["target_time_local"].max(),
            })

    return pd.DataFrame(rows, columns=[
        "reference", "model", "matched_forecasts", "cities", "MAE_C",
        "RMSE_C", "bias_C", "first_target", "last_target",
    ])


# --------------------------------------------------
# Main
# --------------------------------------------------

def verify(verbose=True):
    """Fill in available references, save the log and the summary."""

    log = load_log()
    if log.empty:
        if verbose:
            print("The forecast log is empty. Generate forecasts first.")
        return summarise(log)

    archive_cache, station_cache = {}, {}
    new_archive = new_station = 0

    for index, row in log.iterrows():
        city = str(row["city"])
        target = row["target_time_local"]

        # Met Éireann first: its window closes after two days.
        status = str(row["met_eireann_status"] or "")
        if pd.isna(row["met_eireann_temperature_c"]) and not status.startswith(
            "unavailable"
        ):
            try:
                value, status = fetch_station_temperature(
                    city, target, station_cache
                )
            except (requests.RequestException, ValueError) as exc:
                value, status = None, f"pending: {exc}"
            log.at[index, "met_eireann_status"] = status
            log.at[index, "met_eireann_station"] = STATION_LABELS.get(city)
            if value is not None:
                log.at[index, "met_eireann_temperature_c"] = value
                log.at[index, "met_eireann_recorded_utc"] = utc_now_iso()
                new_station += 1

        if pd.isna(row["reference_temperature_c"]):
            try:
                value, _ = fetch_reference_temperature(
                    city, target, archive_cache
                )
            except (requests.RequestException, ValueError):
                value = None
            if value is not None:
                log.at[index, "reference_temperature_c"] = value
                log.at[index, "reference_source"] = OPEN_METEO_SOURCE
                log.at[index, "reference_recorded_utc"] = utc_now_iso()
                new_archive += 1

    save_log(log)
    version = current_model_version()
    summary = summarise(log, version)
    summary.to_csv(RESULTS_PATH, index=False)

    if verbose:
        print("========== LIVE FORECAST VERIFICATION ==========")
        current = (log["model_version"] == version).sum()
        print(f"Forecast records: {len(log)} "
              f"({current} from current model version {version})")
        print(f"Newly matched — Met Éireann: {new_station}, "
              f"Open-Meteo archive: {new_archive}")
        if summary.empty:
            print("No matched forecasts yet; run again later.")
        else:
            print(summary.drop(columns=["first_target", "last_target"])
                  .round(3).to_string(index=False))
        print(f"\nLog: {LOG_PATH}\nSummary: {RESULTS_PATH}")

    return summary


if __name__ == "__main__":
    verify()
