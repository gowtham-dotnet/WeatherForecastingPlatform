# Weather Forecasting Platform

MSc dissertation project: *Design and Evaluation of a Scalable Big Data Framework for Short-Term Temperature Forecasting Using Machine Learning*.

The platform downloads historical hourly weather for four Irish cities (Dublin, Cork, Galway, Limerick, 2019–2024) from the Open-Meteo archive. It then:

- builds forecasting features that use only past data
- compares tuned machine-learning models with simple baselines, 1 to 24 hours ahead
- logs live forecasts every hour and checks them against Met Éireann station observations
- benchmarks Pandas against Apache Spark
- shows everything in an interactive Streamlit dashboard

## Setup

Requires Python 3.13 and Java 17+ for PySpark. Package versions are pinned in `requirements.txt`, and the saved models need the same scikit-learn version.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Trained models

The trained models are too large for git (Random Forest is about 380 MB). They are attached to the GitHub release **v2.0** with the processed data. To use them without retraining:

```bash
gh release download v2.0 --pattern "*.joblib" --dir models/trained
```

Or download `linear_regression.joblib`, `random_forest.joblib` and `gradient_boosting.joblib` from the release page into `models/trained/`. They need scikit-learn 1.9.1 (pinned in `requirements.txt`). Release v1.0 holds the original 12-feature models.

## Pipeline

Run the commands from the project root, in this order:

| Step | Command | Output |
|---|---|---|
| 1. Restore the data snapshot | `python -m src.data.snapshot` | `data/processed/weather_multicity_2019_2024.parquet` |
| 2. (Optional) Re-download | `python -m src.data.ingestion` then `python -m src.data.validate_multicity` | `data/raw/multi_city/`, `data/processed/weather_multicity_2019_2024_redownload.parquet` |
| 3. Exploratory analysis | `python -m src.visualization.exploratory_analysis` | `reports/figures/`, `reports/eda_city_summary.csv` |
| 4. (Optional) Load into SQLite | `python -m src.database.weather_database` | `data/database/weather.db` |
| 5. Build features | `python -m src.features.build_features` | `data/processed/weather_forecasting_features.parquet` |
| 6. Tune models | `python -m src.models.tune_models` | `models/trained/best_params.json`, `reports/tuning_results.csv` |
| 7. Train one-hour-ahead models | `python -m src.models.train_models` | `models/trained/`, `reports/model_evaluation.csv` |
| 8. Per-city and per-month evaluation | `python -m src.evaluation.detailed_evaluation` then `python -m src.evaluation.plot_monthly_evaluation` | `reports/evaluation_by_*.csv`, figure |
| 9. Multi-horizon experiment | `python -m src.models.multi_horizon` | `reports/multi_horizon_*.csv`, figure |
| 10. Pandas vs Spark scalability | `python -m src.evaluation.scalability_experiment_v3` (add `--scales 100 --append` for a larger size) then `python -m src.evaluation.plot_scalability_v3` | `reports/scalability_results_v3.csv`, figure |
| 11. Dashboard | `streamlit run app.py` | |

### Data snapshot

Every reported result uses the dataset in `data/snapshot/` (210,432 hourly records, SHA-256 checksum in `SNAPSHOT.json`). It is kept in the repository because the original data can no longer be downloaded again. Open-Meteo's default archive model has changed since it was downloaded, and a new download now differs in about 92% of rows (mean difference 0.5 °C). `python -m src.data.snapshot --check` verifies the checksum without changing anything.

The download script now asks for a named model (`ecmwf_ifs`), so future downloads stay the same if the default changes again. When `data/processed/` already holds the snapshot, `validate_multicity` writes a separate `..._redownload.parquet` file instead of overwriting it. Pass `--overwrite-snapshot` to replace it on purpose.

`src/data/clean_data.py` and `src/data/inspect_data.py` come from the earlier single-city (Dublin) stage. `scalability_experiment.py` (v1) and `scalability_experiment_v2.py` are superseded by v3. They are kept for the record.

### Pandas vs Spark on Windows

The benchmark runs on Windows, macOS and Linux. On Windows, Spark also needs Hadoop's `winutils.exe` to write Parquet files:

1. Download `winutils.exe` and `hadoop.dll` for Hadoop 3.x and put them in `C:\hadoop\bin`.
2. Set `HADOOP_HOME=C:\hadoop` and add `%HADOOP_HOME%\bin` to `PATH`.
3. Open a new terminal.

The script checks for these files before it starts. Peak memory is measured as the peak working set on Windows and as maximum resident set size on macOS/Linux. Close other heavy programs while it runs; the 100× size needs about 10 GB of RAM.

## Live evaluation

Each run of `python -m src.evaluation.live_cycle`:

1. forecasts the next hour for every city with every saved model and logs the forecasts to `reports/live_forecast_log.csv`. A forecast for the same city, model and hour is only logged once.
2. matches earlier forecasts with what actually happened, using two references:
   - **Met Éireann station observations** (independent measurements, published in whole degrees). Stations: Dublin Airport, Cork Airport, Athenry for Galway and Shannon Airport for Limerick. The service only keeps today and yesterday, so the cycle must run at least once a day.
   - **Open-Meteo archive** (reanalysis estimates, usually available after a few days).
3. writes accuracy for each reference, model and persistence baseline to `reports/live_forecast_evaluation.csv`.

### Scheduling the live evaluation

To collect several weeks of results, run the cycle every hour.

- **macOS / Linux:** `scripts/install_live_schedule.sh` installs an hourly job, running at :05 past each hour. `scripts/install_live_schedule.sh --remove` uninstalls it. Output goes to `logs/live_cycle.log`.
- **Windows** (from the project folder, in Command Prompt):

  ```bat
  schtasks /Create /SC HOURLY /MO 1 /TN WeatherLiveCycle /TR "cmd /c cd /d %CD% && .venv\Scripts\python.exe -m src.evaluation.live_cycle >> logs\live_cycle.log 2>&1"
  ```

  To remove it: `schtasks /Delete /TN WeatherLiveCycle /F`.

The computer has to be on, and online, for the job to run.

## Tests

```bash
pytest
```

The tests check that:

- lag, rolling-mean, calendar and target features use the correct hours and never mix data from different cities
- the live forecast builds exactly the same features as training
- gaps and duplicate timestamps are rejected
- the train/test split is chronological for each city
- the Met Éireann client rejects data from the wrong station and skips missing readings
- the live accuracy summary scores models and the persistence baseline correctly
- the Diebold–Mariano test behaves correctly
- the data snapshot matches its checksum
- the scalability benchmark imports and measures memory without the Unix-only `resource` module, as on Windows

## Method summary

- **Features (16):** current weather; temperature lags of 1, 3, 24 and 168 hours; a 24-hour rolling mean of the previous hours (excluding the current hour); one-hour lags of humidity, precipitation and wind; and hour of day and day of year encoded as sine/cosine.
- **Split:** each city is split chronologically. The first 80% is used for training and the last 20% for testing (Oct 2023 – Dec 2024). Rows are never shuffled.
- **Tuning:** randomised search with rolling-origin cross-validation (`TimeSeriesSplit`, 4 folds, one-week gap), using the training period only.
- **Models:** Linear Regression, Random Forest and Gradient Boosting (`HistGradientBoostingRegressor`), compared with persistence and 24-hour seasonal-persistence baselines.
- **Metrics:** MAE and RMSE overall, per city, per month and per horizon (1, 3, 6 and 24 hours). Differences between models are tested with the Diebold–Mariano test.
- **Scalability:** Pandas and Spark (local mode) read the same Parquet files and are compared on two tasks: a grouped aggregation and the full feature-engineering pipeline. Data sizes go from 210k to 21M rows. The runs record end-to-end time, in-memory time and peak memory, and check that both engines produce the same output.

## Data sources and licences

- [Open-Meteo](https://open-meteo.com/) Historical Weather and Forecast APIs (CC BY 4.0).
- [Met Éireann](https://www.met.ie/) hourly station observations (CC BY 4.0).

## Limitations

- Spark runs on one machine in local mode, not on a cluster.
- The larger benchmark datasets repeat historical rows. They are workload for timing, not new observations.
- Open-Meteo values are reanalysis estimates, not readings from a weather station.
- Met Éireann temperatures are whole degrees. The Galway and Limerick stations are about 20 km from the cities.
