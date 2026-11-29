
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "data" / "processed"
    / "weather_forecasting_features.parquet"
)

OUTPUT_DIR = ROOT / "reports"
CITY_OUTPUT = OUTPUT_DIR / "evaluation_by_city.csv"
MONTH_OUTPUT = OUTPUT_DIR / "evaluation_by_month.csv"

FEATURES = [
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

TARGET = "target_temperature_next_hour"


def metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
    }


def main():
    df = pd.read_parquet(DATA_PATH)
    df = df.sort_values(["location", "time"]).reset_index(drop=True)

    train_parts = []
    test_parts = []

    # Keep the same chronological split as the first experiment.
    for _, city_df in df.groupby("location", sort=True):
        city_df = city_df.sort_values("time").reset_index(drop=True)
        cut = int(len(city_df) * 0.80)
        train_parts.append(city_df.iloc[:cut])
        test_parts.append(city_df.iloc[cut:])

    train = pd.concat(train_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True)

    linear = LinearRegression()
    linear.fit(train[FEATURES], train[TARGET])

    forest = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    forest.fit(train[FEATURES], train[TARGET])

    test = test.copy()
    test["prediction_persistence"] = test["temperature_2m"]
    test["prediction_linear"] = linear.predict(test[FEATURES])
    test["prediction_forest"] = forest.predict(test[FEATURES])

    model_predictions = {
        "Persistence baseline": "prediction_persistence",
        "Linear Regression": "prediction_linear",
        "Random Forest": "prediction_forest",
    }

    city_rows = []

    for city, city_test in test.groupby("location", sort=True):
        for model_name, prediction_column in model_predictions.items():
            row = {
                "city": city,
                "model": model_name,
            }
            row.update(
                metrics(
                    city_test[TARGET],
                    city_test[prediction_column],
                )
            )
            city_rows.append(row)

    city_results = pd.DataFrame(city_rows)

    test["month"] = pd.to_datetime(test["time"]).dt.to_period("M").astype(str)

    month_rows = []

    for (month, city), group in test.groupby(
        ["month", "location"], sort=True
    ):
        for model_name, prediction_column in model_predictions.items():
            row = {
                "month": month,
                "city": city,
                "model": model_name,
            }
            row.update(
                metrics(
                    group[TARGET],
                    group[prediction_column],
                )
            )
            month_rows.append(row)

    month_results = pd.DataFrame(month_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    city_results.to_csv(CITY_OUTPUT, index=False)
    month_results.to_csv(MONTH_OUTPUT, index=False)

    print("========== PERFORMANCE BY CITY ==========")
    print(city_results.round(4).to_string(index=False))

    print("\n========== PERFORMANCE BY MONTH AND CITY ==========")
    print(month_results.head(24).round(4).to_string(index=False))

    print("\nSaved:")
    print(CITY_OUTPUT)
    print(MONTH_OUTPUT)


if __name__ == "__main__":
    main()
