"""
Hyperparameter tuning with rolling-origin (time-series) cross-validation.

Only the training portion of the chronological split is used, so the
test period stays untouched for the final evaluation in
train_models.py.

Folds: the training rows are ordered by time (all cities together) and
split with TimeSeriesSplit. Each fold trains on an earlier period and
validates on the period that follows, with a one-week gap so validation
rows are not immediately adjacent to training rows.

Outputs:
- models/trained/best_params.json   (read by build_models())
- reports/tuning_results.csv         (every candidate, per-fold MAE)

Usage:
    python -m src.models.tune_models
    python -m src.models.train_models   # retrain with tuned settings
"""

from pathlib import Path
from time import perf_counter
import json

import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from src.models.train_models import (
    BEST_PARAMS_PATH,
    FEATURE_COLUMNS,
    INPUT_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    build_models,
    chronological_split,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "reports" / "tuning_results.csv"

N_SPLITS = 4
N_CITIES = 4
GAP_HOURS = 168
N_CANDIDATES = 12

SEARCH_SPACES = {
    "Random Forest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [10, 15, 20, None],
        "min_samples_leaf": [1, 2, 5, 10],
        "max_features": [1.0, 0.5, "sqrt"],
    },
    "Gradient Boosting": {
        "learning_rate": [0.03, 0.05, 0.1],
        "max_iter": [300, 500, 800],
        "max_leaf_nodes": [15, 31, 63],
        "min_samples_leaf": [20, 50, 100],
        "l2_regularization": [0.0, 0.1, 1.0],
    },
}


def main():
    df = pd.read_parquet(INPUT_PATH)
    train, _ = chronological_split(df)

    # Order by time across all cities so folds are chronological.
    train = train.sort_values(["time", "location"]).reset_index(drop=True)
    X = train[FEATURE_COLUMNS]
    y = train[TARGET_COLUMN]

    splitter = TimeSeriesSplit(
        n_splits=N_SPLITS, gap=GAP_HOURS * N_CITIES
    )
    for number, (fit_rows, valid_rows) in enumerate(splitter.split(X), 1):
        print(
            f"Fold {number}: train to {train['time'].iloc[fit_rows[-1]]}, "
            f"validate {train['time'].iloc[valid_rows[0]]} to "
            f"{train['time'].iloc[valid_rows[-1]]}"
        )

    # Start from the untuned defaults so tuning is reproducible.
    defaults = build_models(use_tuned=False)
    best_params = {}
    all_rows = []

    for model_name, space in SEARCH_SPACES.items():
        print(f"\nTuning {model_name} ({N_CANDIDATES} candidates)...")
        start = perf_counter()

        search = RandomizedSearchCV(
            defaults[model_name],
            space,
            n_iter=N_CANDIDATES,
            scoring="neg_mean_absolute_error",
            cv=splitter,
            random_state=RANDOM_STATE,
            n_jobs=1,  # the models themselves use all cores
            refit=False,
            verbose=0,
        )
        search.fit(X, y)

        results = pd.DataFrame(search.cv_results_)
        for _, row in results.iterrows():
            all_rows.append({
                "model": model_name,
                "params": json.dumps(row["params"]),
                "mean_mae": -row["mean_test_score"],
                "std_mae": row["std_test_score"],
                **{
                    f"fold_{i + 1}_mae": -row[f"split{i}_test_score"]
                    for i in range(N_SPLITS)
                },
                "rank": row["rank_test_score"],
            })

        best_params[model_name] = search.best_params_
        print(
            f"  best MAE {-search.best_score_:.4f} with "
            f"{search.best_params_} ({perf_counter() - start:.0f}s)"
        )

    BEST_PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BEST_PARAMS_PATH, "w", encoding="utf-8") as file:
        json.dump(
            {
                "method": (
                    f"RandomizedSearchCV, {N_CANDIDATES} candidates, "
                    f"TimeSeriesSplit({N_SPLITS} folds, gap "
                    f"{GAP_HOURS} h) on the training period only; "
                    "scoring MAE."
                ),
                "params": best_params,
            },
            file,
            indent=2,
        )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).sort_values(["model", "rank"]).to_csv(
        RESULTS_PATH, index=False
    )
    print(f"\nSaved: {BEST_PARAMS_PATH}\n       {RESULTS_PATH}")


if __name__ == "__main__":
    main()
