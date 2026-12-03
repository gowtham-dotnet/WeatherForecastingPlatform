# Weather Forecasting Platform

MSc dissertation project: *Design and Evaluation of a Scalable Big Data Framework for Short-Term Temperature Forecasting Using Machine Learning*.

The platform downloads historical hourly weather for four Irish cities (Dublin, Cork, Galway, Limerick, 2019–2024) from the Open-Meteo archive. It then:

- builds forecasting features that use only past data
- compares machine-learning models with simple baselines
- benchmarks Pandas against Apache Spark
- shows everything in a Streamlit dashboard

## Setup

Requires Python 3.11+ and Java 17+ for PySpark.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Pipeline

Run the commands from the project root, in this order:

| Step | Command | Output |
|---|---|---|
| 1. Download data | `python -m src.data.ingestion` | `data/raw/multi_city/` |
| 2. Validate and combine cities | `python -m src.data.validate_multicity` | `data/processed/weather_multicity_2019_2024.parquet` |
| 3. (Optional) Load into SQLite | `python -m src.database.weather_database` | `data/database/weather.db` |
| 4. Build features | `python -m src.features.build_features` | `data/processed/weather_forecasting_features.parquet` |
| 5. Train one-hour-ahead models | `python -m src.models.train_models` | `models/trained/`, `reports/model_evaluation.csv` |
| 6. Per-city and per-month evaluation | `python -m src.evaluation.detailed_evaluation` then `python -m src.evaluation.plot_monthly_evaluation` | `reports/evaluation_by_*.csv`, figure |
| 7. Multi-horizon experiment | `python -m src.models.multi_horizon` | `reports/multi_horizon_*.csv`, figure |
| 8. Pandas vs Spark scalability | `python -m src.evaluation.scalability_experiment_v3` (add `--scales 100 --append` for a larger size) then `python -m src.evaluation.plot_scalability_v3` | `reports/scalability_results_v3.csv`, figure |
| 9. Dashboard | `streamlit run app.py` | |

Live forecasts made in the dashboard are logged to `reports/live_forecast_log.csv`. To compare them with the temperatures that were later recorded, run `python -m src.evaluation.verify_live_forecasts`.

`src/data/clean_data.py`, `src/data/inspect_data.py` and `src/visualization/exploratory_analysis.py` come from the earlier single-city (Dublin) stage. They produce the exploratory figures in `reports/figures/`.

## Tests

```bash
pytest
```

The tests check that:

- lag, rolling-mean and target features use the correct hours and never mix data from different cities
- gaps and duplicate timestamps are rejected
- the train/test split is chronological for each city
- the Diebold–Mariano test behaves correctly

## Method summary

- **Features:** current weather; temperature lags of 1, 3, 24 and 168 hours; a 24-hour rolling mean of the previous hours (excluding the current hour); and one-hour lags of humidity, precipitation and wind. The multi-horizon experiment adds hour-of-day and day-of-year as sine/cosine features.
- **Split:** each city is split chronologically. The first 80% is used for training and the last 20% for testing (Oct 2023 – Dec 2024). Rows are never shuffled.
- **Models:** Linear Regression, Random Forest and Gradient Boosting (`HistGradientBoostingRegressor`), compared with persistence and 24-hour seasonal-persistence baselines.
- **Metrics:** MAE and RMSE overall, per city, per month and per horizon (1, 3, 6 and 24 hours). Differences between models are tested with the Diebold–Mariano test.
- **Scalability:** Pandas and Spark (local mode) read the same Parquet files and are compared on two tasks: a grouped aggregation and the full feature-engineering pipeline. Data sizes go from 210k to 10.5M rows. The runs record end-to-end time, in-memory time and peak memory, and check that both engines produce the same output.

## Limitations

- Spark runs on one machine in local mode, not on a cluster.
- The larger benchmark datasets repeat historical rows. They are workload for timing, not new observations.
- Open-Meteo archive values are reanalysis estimates, not readings from a weather station.
