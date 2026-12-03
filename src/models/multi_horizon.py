"""
Multi-horizon temperature forecasting experiment.

The main pipeline (train_models.py) forecasts one hour ahead, where the
persistence baseline is already strong. This experiment forecasts
1, 3, 6 and 24 hours ahead to show how model differences grow with the
horizon, and tests whether those differences are statistically
significant (Diebold-Mariano test).

Design:
- Same leakage-aware features as the main pipeline, plus calendar
  features (hour of day, day of year as sine/cosine), which are known
  in advance.
- Target for horizon h: temperature at time t + h in the same city.
- Every horizon is evaluated on the same test rows (rows lacking a
  24-hour-ahead target are removed for all horizons).
- Same per-city chronological 80/20 split as train_models.py.
- Baselines: persistence (temperature at t) and seasonal persistence
  (temperature 24 hours before the target hour).

Outputs (reports/):
- multi_horizon_evaluation.csv: MAE and RMSE per horizon and model
- multi_horizon_significance.csv: Diebold-Mariano tests
- multi_horizon_feature_importance.csv: permutation importance
- figures/multi_horizon_mae.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance

from src.models.train_models import (
    FEATURE_COLUMNS,
    RANDOM_STATE,
    build_models,
    calculate_metrics,
    chronological_split,
)


ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = (
    ROOT / "data" / "processed" / "weather_forecasting_features.parquet"
)
REPORTS_DIR = ROOT / "reports"
EVALUATION_PATH = REPORTS_DIR / "multi_horizon_evaluation.csv"
SIGNIFICANCE_PATH = REPORTS_DIR / "multi_horizon_significance.csv"
IMPORTANCE_PATH = REPORTS_DIR / "multi_horizon_feature_importance.csv"
FIGURE_PATH = REPORTS_DIR / "figures" / "multi_horizon_mae.png"

HORIZONS = [1, 3, 6, 24]
CALENDAR_COLUMNS = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
MODEL_FEATURES = FEATURE_COLUMNS + CALENDAR_COLUMNS
IMPORTANCE_SAMPLE = 20_000


def add_calendar_features(df):
    hour = df["time"].dt.hour
    day_of_year = df["time"].dt.dayofyear
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    return df


def add_horizon_targets(df):
    """Temperature h hours ahead, and the seasonal-persistence value."""

    gaps = df.groupby("location")["time"].diff().dropna()
    if not gaps.eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Feature data is not hourly-continuous per city.")

    grouped = df.groupby("location", sort=False)["temperature_2m"]
    for h in HORIZONS:
        df[f"target_h{h}"] = grouped.shift(-h)
        # Temperature 24 h before the target hour, i.e. at t + h - 24.
        df[f"seasonal_h{h}"] = grouped.shift(24 - h)

    required = [f"target_h{h}" for h in HORIZONS] + [
        f"seasonal_h{h}" for h in HORIZONS
    ]
    return df.dropna(subset=required).reset_index(drop=True)


def diebold_mariano(errors_a, errors_b, horizon, groups):
    """
    Two-sided Diebold-Mariano test on absolute-error loss with the
    Harvey-Leybourne-Newbold small-sample correction. Autocovariances
    are computed within each city so city boundaries are not mixed.
    Negative statistic: model A has lower error than model B.
    """

    d = np.abs(errors_a) - np.abs(errors_b)
    n = len(d)
    mean_d = d.mean()
    centred = d - mean_d

    gamma = np.zeros(horizon)
    for _, index in pd.Series(np.arange(n)).groupby(groups):
        series = centred[index.to_numpy()]
        for lag in range(horizon):
            gamma[lag] += np.dot(series[lag:], series[: len(series) - lag])
    gamma /= n

    long_run_variance = gamma[0] + 2 * gamma[1:].sum()
    if long_run_variance <= 0:
        return np.nan, np.nan

    statistic = mean_d / np.sqrt(long_run_variance / n)
    correction = np.sqrt(
        (n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n
    )
    statistic *= correction
    p_value = 2 * stats.t.sf(abs(statistic), df=n - 1)
    return statistic, p_value


def main():
    df = pd.read_parquet(INPUT_PATH)
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values(["location", "time"]).reset_index(drop=True)

    df = add_calendar_features(df)
    df = add_horizon_targets(df)

    train, test = chronological_split(df)
    print(f"Training rows: {len(train):,}; testing rows: {len(test):,}")
    print(f"Test period: {test['time'].min()} to {test['time'].max()}")

    evaluation_rows = []
    significance_rows = []
    importance_rows = []

    for h in HORIZONS:
        target = f"target_h{h}"
        y_test = test[target].to_numpy()
        print(f"\n=== Horizon t+{h}h ===")

        predictions = {
            "Persistence baseline": test["temperature_2m"].to_numpy(),
            "Seasonal persistence (24h)": test[f"seasonal_h{h}"].to_numpy(),
        }

        fitted = {}
        for name, model in build_models().items():
            model.fit(train[MODEL_FEATURES], train[target])
            predictions[name] = model.predict(test[MODEL_FEATURES])
            fitted[name] = model

        for name, predicted in predictions.items():
            metrics = calculate_metrics(y_test, predicted)
            evaluation_rows.append({
                "horizon_hours": h,
                "model": name,
                "MAE": metrics["MAE"],
                "RMSE": float(metrics["RMSE"]),
            })
            print(
                f"{name:28s} MAE={metrics['MAE']:.4f} "
                f"RMSE={float(metrics['RMSE']):.4f}"
            )

        # Significance: every ML model vs persistence, and the best
        # ML model vs the runner-up.
        errors = {name: y_test - p for name, p in predictions.items()}
        ml_names = sorted(
            fitted, key=lambda name: np.abs(errors[name]).mean()
        )
        comparisons = [
            (name, "Persistence baseline") for name in ml_names
        ] + [(ml_names[0], ml_names[1])]

        for model_a, model_b in comparisons:
            statistic, p_value = diebold_mariano(
                errors[model_a], errors[model_b], h, test["location"]
            )
            significance_rows.append({
                "horizon_hours": h,
                "model_a": model_a,
                "model_b": model_b,
                "mae_a": np.abs(errors[model_a]).mean(),
                "mae_b": np.abs(errors[model_b]).mean(),
                "dm_statistic": statistic,
                "p_value": p_value,
                "a_significantly_better_5pct": bool(
                    statistic < 0 and p_value < 0.05
                ),
            })

        # Permutation importance of the best model on a test sample.
        best = ml_names[0]
        sample = test.sample(
            min(IMPORTANCE_SAMPLE, len(test)), random_state=RANDOM_STATE
        )
        importance = permutation_importance(
            fitted[best],
            sample[MODEL_FEATURES],
            sample[target],
            scoring="neg_mean_absolute_error",
            n_repeats=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        for feature, mean, std in zip(
            MODEL_FEATURES,
            importance.importances_mean,
            importance.importances_std,
        ):
            importance_rows.append({
                "horizon_hours": h,
                "model": best,
                "feature": feature,
                "mae_increase_mean": mean,
                "mae_increase_std": std,
            })

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    evaluation = pd.DataFrame(evaluation_rows)
    evaluation.to_csv(EVALUATION_PATH, index=False)
    pd.DataFrame(significance_rows).to_csv(SIGNIFICANCE_PATH, index=False)
    pd.DataFrame(importance_rows).to_csv(IMPORTANCE_PATH, index=False)

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name, rows in evaluation.groupby("model", sort=False):
        ax.plot(rows["horizon_hours"], rows["MAE"], marker="o", label=name)
    ax.set_xscale("log")
    ax.set_xticks(HORIZONS)
    ax.set_xticklabels([f"t+{h}h" for h in HORIZONS])
    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("MAE (°C)")
    ax.set_title("Forecast error by horizon (chronological test set)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=300)
    plt.close(fig)

    print("\n" + evaluation.pivot(
        index="model", columns="horizon_hours", values="MAE"
    ).round(4).to_string())
    print("\n" + pd.DataFrame(significance_rows)[
        ["horizon_hours", "model_a", "model_b", "dm_statistic", "p_value"]
    ].round(4).to_string(index=False))
    print(f"\nSaved: {EVALUATION_PATH}\n       {SIGNIFICANCE_PATH}")
    print(f"       {IMPORTANCE_PATH}\n       {FIGURE_PATH}")


if __name__ == "__main__":
    main()
