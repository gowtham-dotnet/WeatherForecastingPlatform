from pathlib import Path

import joblib
import pandas as pd

from src.models.train_models import (
    FEATURE_COLUMNS,
    MODEL_DIR,
    MODEL_FILES,
    TARGET_COLUMN,
    calculate_metrics as metrics,
    chronological_split,
)


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "data" / "processed"
    / "weather_forecasting_features.parquet"
)

OUTPUT_DIR = ROOT / "reports"
CITY_OUTPUT = OUTPUT_DIR / "evaluation_by_city.csv"
MONTH_OUTPUT = OUTPUT_DIR / "evaluation_by_month.csv"

FEATURES = FEATURE_COLUMNS
TARGET = TARGET_COLUMN


def main():
    df = pd.read_parquet(DATA_PATH)
    df = df.sort_values(["location", "time"]).reset_index(drop=True)

    # Same chronological split as train_models.py.
    _, test = chronological_split(df)
    test = test.copy()

    # Evaluate the saved models (run train_models.py first) so the
    # detailed results describe exactly the models the dashboard uses.
    model_predictions = {"Persistence baseline": "prediction_persistence"}
    test["prediction_persistence"] = test["temperature_2m"]

    for model_name, file_name in MODEL_FILES.items():
        model_path = MODEL_DIR / file_name
        if not model_path.exists():
            print(f"Skipping {model_name}: {model_path} not found.")
            continue

        column = f"prediction_{file_name.removesuffix('.joblib')}"
        model = joblib.load(model_path)
        test[column] = model.predict(test[FEATURES])
        model_predictions[model_name] = column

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
