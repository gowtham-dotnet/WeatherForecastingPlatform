
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models" / "trained"

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "weather_forecasting_features.parquet"
)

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


def main():
    linear_path = MODEL_DIR / "linear_regression.joblib"
    forest_path = MODEL_DIR / "random_forest.joblib"

    for path in [linear_path, forest_path, DATA_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file missing: {path}")

    print("Loading saved models...")
    linear_model = joblib.load(linear_path)
    forest_model = joblib.load(forest_path)

    df = pd.read_parquet(DATA_PATH)
    sample = df[FEATURES].head(5)

    linear_predictions = linear_model.predict(sample)
    forest_predictions = forest_model.predict(sample)

    print("\n========== SAVED MODEL TEST ==========")
    print("Sample rows:", len(sample))

    print("\nLinear Regression predictions:")
    print(linear_predictions)

    print("\nRandom Forest predictions:")
    print(forest_predictions)

    if len(linear_predictions) != 5 or len(forest_predictions) != 5:
        raise RuntimeError("Unexpected prediction count.")

    if not pd.Series(linear_predictions).notna().all():
        raise RuntimeError("Linear Regression produced invalid predictions.")

    if not pd.Series(forest_predictions).notna().all():
        raise RuntimeError("Random Forest produced invalid predictions.")

    print("\nPASS: Both saved models loaded and generated five predictions.")


if __name__ == "__main__":
    main()
