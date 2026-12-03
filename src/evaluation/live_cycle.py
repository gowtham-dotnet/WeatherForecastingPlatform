"""
One live-evaluation cycle, intended to run every hour on a schedule:

1. Forecast the next hour for every city with every saved model and
   log it (skipping city/model/target hours already logged).
2. Match logged forecasts with Met Éireann observations and the
   Open-Meteo archive, and update the accuracy summary.

Run manually:  python -m src.evaluation.live_cycle
Schedule:      see scripts/install_live_schedule.sh (macOS/Linux) or
               the README (Windows Task Scheduler).
"""

from datetime import datetime, timezone

from src.data.live_weather import CITIES
from src.evaluation.live_forecast_log import record_forecast
from src.evaluation.verify_live_forecasts import verify
from src.models.live_forecast import forecast_city, load_models


def run_cycle():
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"[{started}] Live cycle started")

    models = load_models()
    for city in CITIES:
        try:
            forecast = forecast_city(city, models)
        except Exception as exc:  # one city failing must not stop the rest
            print(f"  {city}: forecast failed: {exc}")
            continue

        written = [
            name
            for name, value in forecast.predictions.items()
            if record_forecast(
                city=city,
                model=name,
                input_time=forecast.input_time,
                target_time=forecast.target_time,
                predicted_temperature=value,
                input_temperature=forecast.input_temperature,
                skip_duplicates=True,
                model_version=forecast.model_version,
            )
        ]
        print(
            f"  {city}: target {forecast.target_time:%Y-%m-%d %H:%M}, "
            f"logged {len(written)} new forecast(s)"
        )

    verify(verbose=True)


if __name__ == "__main__":
    run_cycle()
