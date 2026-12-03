from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.features.build_features import FEATURE_COLUMNS, TARGET_COLUMN


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "weather_forecasting_features.parquet"
)

OUTPUT_DIR = PROJECT_ROOT / "reports"
OUTPUT_PATH = OUTPUT_DIR / "model_evaluation.csv"

TEST_FRACTION = 0.20
RANDOM_STATE = 42

MODEL_DIR = PROJECT_ROOT / "models" / "trained"
BEST_PARAMS_PATH = MODEL_DIR / "best_params.json"

# Display name -> saved model file. Shared by the evaluation
# scripts and the dashboard so every component uses the same models.
MODEL_FILES = {
    "Linear Regression": "linear_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "Gradient Boosting": "gradient_boosting.joblib",
}


def load_tuned_params():
    """Settings chosen by tune_models.py, or {} if not tuned yet."""

    if not BEST_PARAMS_PATH.exists():
        return {}
    with open(BEST_PARAMS_PATH, "r", encoding="utf-8") as file:
        return json.load(file).get("params", {})


def build_models(use_tuned=True):
    """
    Return untrained model instances keyed by display name.

    When use_tuned is True and tune_models.py has been run, the tuned
    settings replace the defaults below.
    """

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        # Built-in early stopping holds out a random (not
        # chronological) validation sample, so it is disabled.
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=500,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            early_stopping=False,
            random_state=RANDOM_STATE,
        ),
    }

    if use_tuned:
        for name, params in load_tuned_params().items():
            if name in models:
                models[name].set_params(**params)

    return models


def chronological_split(df):
    """Split each city's timeline without random shuffling."""

    train_parts = []
    test_parts = []

    for city, city_df in df.groupby("location", sort=True):
        city_df = city_df.sort_values("time").reset_index(drop=True)

        split_index = int(len(city_df) * (1 - TEST_FRACTION))

        train_parts.append(city_df.iloc[:split_index])
        test_parts.append(city_df.iloc[split_index:])

        print(
            f"{city}: training={split_index:,}, "
            f"testing={len(city_df) - split_index:,}"
        )

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)

    return train_df, test_df


def calculate_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
    }


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {INPUT_PATH}"
        )

    df = pd.read_parquet(INPUT_PATH)
    df = df.sort_values(["location", "time"]).reset_index(drop=True)

    required = FEATURE_COLUMNS + [TARGET_COLUMN, "location", "time"]

    if df[required].isna().any().any():
        raise ValueError(
            "Missing values found in modelling data."
        )

    train_df, test_df = chronological_split(df)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN]

    # Baseline: next hour equals the current hour.
    baseline_predictions = test_df["temperature_2m"].to_numpy()

    results = []

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions,
    )

    results.append({
        "model": "Persistence baseline",
        **baseline_metrics,
    })

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for model_name, model in build_models().items():
        print(f"Training {model_name}...")

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        results.append({
            "model": model_name,
            **calculate_metrics(y_test, predictions),
        })

        # Save trained models for reuse by the dashboard.
        joblib.dump(model, MODEL_DIR / MODEL_FILES[model_name])

    metadata = {
        "target": TARGET_COLUMN,
        "features": FEATURE_COLUMNS,
        "test_fraction": TEST_FRACTION,
        "random_state": RANDOM_STATE,
        "training_rows": len(train_df),
        "testing_rows": len(test_df),
        "training_period": [
            str(train_df["time"].min()),
            str(train_df["time"].max()),
        ],
        "testing_period": [
            str(test_df["time"].min()),
            str(test_df["time"].max()),
        ],
        "model_files": MODEL_FILES,
        "tuned_params": load_tuned_params(),
        "metrics": results,
    }

    with open(
        MODEL_DIR / "model_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=2)
    
    print(f"\nSaved trained models to: {MODEL_DIR}")

    results_df = pd.DataFrame(results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\n========== MODEL EVALUATION RESULTS ==========")
    print(results_df.round(4).to_string(index=False))

    print("\nEvaluation period:")
    print(f"Start: {test_df['time'].min()}")
    print(f"End:   {test_df['time'].max()}")

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
