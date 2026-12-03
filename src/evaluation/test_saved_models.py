from pathlib import Path

import joblib
import pandas as pd

from src.models.train_models import FEATURE_COLUMNS, MODEL_DIR, MODEL_FILES


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "weather_forecasting_features.parquet"
)

SAMPLE_ROWS = 5


def main():
    model_paths = {
        name: MODEL_DIR / file_name
        for name, file_name in MODEL_FILES.items()
    }

    for path in [*model_paths.values(), DATA_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file missing: {path}")

    sample = pd.read_parquet(DATA_PATH)[FEATURE_COLUMNS].head(SAMPLE_ROWS)

    print("\n========== SAVED MODEL TEST ==========")
    print("Sample rows:", len(sample))

    for name, path in model_paths.items():
        predictions = joblib.load(path).predict(sample)

        print(f"\n{name} predictions:")
        print(predictions)

        if len(predictions) != SAMPLE_ROWS:
            raise RuntimeError(f"{name}: unexpected prediction count.")

        if not pd.Series(predictions).notna().all():
            raise RuntimeError(f"{name} produced invalid predictions.")

    print(
        f"\nPASS: All {len(model_paths)} saved models loaded and "
        f"generated {SAMPLE_ROWS} predictions."
    )


if __name__ == "__main__":
    main()
