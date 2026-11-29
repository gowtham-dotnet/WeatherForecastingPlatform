
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==================================================
# Paths and configuration
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOG_PATH = PROJECT_ROOT / "reports" / "live_forecast_log.csv"
RESULTS_PATH = (
    PROJECT_ROOT / "reports" / "live_forecast_evaluation.csv"
)

TIMEZONE = "Europe/Dublin"
ARCHIVE_API_URL = "https://archive-api.open-meteo.com/v1/archive"

CITIES = {
    "Dublin": {"latitude": 53.3498, "longitude": -6.2603},
    "Cork": {"latitude": 51.8985, "longitude": -8.4756},
    "Galway": {"latitude": 53.2707, "longitude": -9.0568},
    "Limerick": {"latitude": 52.6638, "longitude": -8.6267},
}

REFERENCE_SOURCE = (
    "Open-Meteo Archive API; historical reanalysis/reference data"
)


# ==================================================
# Retrieve reference temperature
# ==================================================

def fetch_reference_temperature(city, target_time):
    """
    Retrieve a reference temperature for the exact target hour.

    Returns the temperature in Celsius, or None when the reference
    is unavailable. Does not substitute a different hour.
    """

    if city not in CITIES:
        raise ValueError(f"Unsupported city: {city}")

    target_time = pd.Timestamp(target_time)

    # The log stores Irish local wall-clock times without a timezone.
    if target_time.tzinfo is not None:
        target_time = target_time.tz_localize(None)

    now_local = datetime.now(
        ZoneInfo(TIMEZONE)
    ).replace(tzinfo=None)

    if target_time.to_pydatetime() > now_local:
        return None, "Target hour is still in the future."

    params = {
        **CITIES[city],
        "start_date": target_time.strftime("%Y-%m-%d"),
        "end_date": target_time.strftime("%Y-%m-%d"),
        "hourly": "temperature_2m",
        "timezone": TIMEZONE,
        "temperature_unit": "celsius",
    }

    response = requests.get(
        ARCHIVE_API_URL,
        params=params,
        timeout=30,
    )
    response.raise_for_status()

    payload = response.json()
    hourly = payload.get("hourly")

    if not hourly or not hourly.get("time"):
        return None, "Archive API returned no hourly reference data."

    times = pd.to_datetime(hourly["time"])
    temperatures = hourly.get("temperature_2m", [])

    reference_data = pd.DataFrame({
        "time": times,
        "temperature_2m": temperatures,
    })

    # Require an exact city-local hourly timestamp match.
    matches = reference_data.loc[
        reference_data["time"] == target_time,
        "temperature_2m",
    ]

    if matches.empty:
        return None, "Exact target hour is not available in the archive."

    value = matches.iloc[0]

    if pd.isna(value):
        return None, "Reference temperature is missing for this hour."

    return float(value), None


# ==================================================
# Load and validate forecast log
# ==================================================

def main():
    if not LOG_PATH.exists():
        raise FileNotFoundError(
            f"Forecast log not found: {LOG_PATH}"
        )

    log = pd.read_csv(LOG_PATH)

    required_columns = {
        "forecast_id",
        "city",
        "model",
        "target_time_local",
        "predicted_temperature_c",
        "reference_temperature_c",
        "reference_source",
        "reference_recorded_utc",
    }

    missing_columns = required_columns - set(log.columns)

    if missing_columns:
        raise ValueError(
            f"Forecast log is missing columns: {sorted(missing_columns)}"
        )

    if log.empty:
        print("The forecast log is empty. Generate forecasts first.")
        return

    # Add a status column to the in-memory results.
    statuses = []
    newly_verified = 0

    print("========== LIVE FORECAST VERIFICATION ==========")
    print(f"Forecast log: {LOG_PATH}")
    print(f"Forecast records: {len(log)}")
    print()

    # Only retrieve references for forecasts not already verified.
    for index, row in log.iterrows():
        existing_reference = row["reference_temperature_c"]

        if pd.notna(existing_reference):
            statuses.append("Already verified")
            continue

        city = str(row["city"])
        target_time = row["target_time_local"]

        print(
            f"Checking {city} target hour {target_time} "
            f"({row['model']})..."
        )

        try:
            reference, reason = fetch_reference_temperature(
                city,
                target_time,
            )

            if reference is None:
                statuses.append(f"Pending: {reason}")
                print(f"  PENDING: {reason}")
                continue

            log.at[index, "reference_temperature_c"] = reference
            log.at[index, "reference_source"] = REFERENCE_SOURCE
            log.at[index, "reference_recorded_utc"] = (
                datetime.now(ZoneInfo("UTC")).isoformat()
            )

            statuses.append("Verified against archive reference")
            newly_verified += 1

            prediction = float(row["predicted_temperature_c"])
            error = prediction - reference

            print(f"  Prediction: {prediction:.2f} °C")
            print(f"  Reference:  {reference:.2f} °C")
            print(f"  Error:      {error:+.2f} °C")

        except (requests.RequestException, ValueError, KeyError) as exc:
            statuses.append(f"Pending: {exc}")
            print(f"  PENDING: API or data error: {exc}")

    # Save references back to the original log.
    log.to_csv(LOG_PATH, index=False)

    # Evaluate only rows with a usable numeric reference.
    verified = log.loc[
        log["reference_temperature_c"].notna()
    ].copy()

    print()
    print(f"Newly verified forecasts: {newly_verified}")
    print(f"Total forecasts with references: {len(verified)}")
    print(f"Forecasts still pending: {len(log) - len(verified)}")

    if verified.empty:
        print(
            "\nNo matched forecasts are available for evaluation yet. "
            "Run this script again later when archive data is available."
        )

        pd.DataFrame(columns=[
            "model",
            "matched_forecasts",
            "MAE_C",
            "RMSE_C",
            "reference_source",
        ]).to_csv(RESULTS_PATH, index=False)

        print(f"Empty evaluation report saved to: {RESULTS_PATH}")
        return

    verified["predicted_temperature_c"] = pd.to_numeric(
        verified["predicted_temperature_c"],
        errors="coerce",
    )
    verified["reference_temperature_c"] = pd.to_numeric(
        verified["reference_temperature_c"],
        errors="coerce",
    )

    verified = verified.dropna(
        subset=[
            "predicted_temperature_c",
            "reference_temperature_c",
        ]
    )

    if verified.empty:
        print("No valid numeric prediction/reference pairs remain.")
        return

    verified["absolute_error_c"] = (
        verified["predicted_temperature_c"]
        - verified["reference_temperature_c"]
    ).abs()

    # Overall metrics, using only matched forecasts.
    overall = {
        "model": "All models combined",
        "matched_forecasts": len(verified),
        "MAE_C": mean_absolute_error(
            verified["reference_temperature_c"],
            verified["predicted_temperature_c"],
        ),
        "RMSE_C": mean_squared_error(
            verified["reference_temperature_c"],
            verified["predicted_temperature_c"],
        ) ** 0.5,
        "reference_source": REFERENCE_SOURCE,
    }

    # Model-level metrics for fair comparison on matched records.
    results = [overall]

    for model_name, model_rows in verified.groupby("model"):
        results.append({
            "model": model_name,
            "matched_forecasts": len(model_rows),
            "MAE_C": mean_absolute_error(
                model_rows["reference_temperature_c"],
                model_rows["predicted_temperature_c"],
            ),
            "RMSE_C": mean_squared_error(
                model_rows["reference_temperature_c"],
                model_rows["predicted_temperature_c"],
            ) ** 0.5,
            "reference_source": REFERENCE_SOURCE,
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_PATH, index=False)

    print("\n========== REFERENCE-BASED EVALUATION ==========")
    print(results_df.round(4).to_string(index=False))

    print(f"\nUpdated forecast log: {LOG_PATH}")
    print(f"Evaluation report: {RESULTS_PATH}")
    print(
        "\nImportant: these metrics compare the saved predictions with "
        "the archive reference. The reference may be reanalysis/modelled "
        "data, not an independent station observation."
    )


if __name__ == "__main__":
    main()
