# Change Report: Weather Forecasting Platform

**Compared:** the original repository (`main`, commit `13865b2`, "Initial commit", 29 Nov 2026) with the improved branch `dissertation-improvements` (3 Dec 2026). Trained models and data are in release **v2.0**.

**Size of change:** 59 files changed, 4,282 lines added, 1,463 removed. Main commits:

| Commit | What it did |
|---|---|
| `9d26712` | Gradient Boosting, Plotly dashboard, scalability view in the dashboard |
| `8dcf0ed` | Spark scalability experiment v3, multi-horizon experiment, tests, README |
| `6e4a54f` | Hyperparameter tuning, calendar features, Met Éireann live evaluation, redesigned dashboard |
| `41f8928` | Frozen data snapshot, pinned download model, Spark benchmark made to run on Windows |
| `f3ee0fd` | Benchmark re-run with the final feature set |
| `7e9ae05`, `5a618d2` | This report; README section on downloading the models from release v2.0 |

---

## 1. Summary

The original repository already had a sound core: data download for four cities, cleaning, leakage-aware features, Linear Regression and Random Forest against a persistence baseline, a first Spark comparison and a Streamlit dashboard.

Measured against the dissertation proposal, it had these gaps:

| Proposal promise | Original state | Now |
|---|---|---|
| Gradient Boosting model | Missing | Added, tuned, best model at 1 and 3 hours ahead |
| Plotly charts in the dashboard | Streamlit's built-in charts only | All charts in Plotly, six-tab dashboard |
| Dashboard shows processing performance | Not shown | "Big data" tab with the Pandas vs Spark results |
| Scalable framework (Pandas vs Spark) | Spark slower at every size, ~20 s fixed overhead, one simple task | Fair comparison up to 21 million rows; Spark faster for aggregation from ~2M rows and uses less memory for feature building from ~5M rows |
| Met Éireann data | Not used | Used as the independent reference for live forecasts |
| Evaluation of forecasts | One horizon, no statistical test | 1, 3, 6 and 24 hours ahead, Diebold–Mariano significance tests, feature importance |
| Reproducibility | Empty README, no tests, unpinned packages, Windows-only paths, data could not be rebuilt | Full README, 18 automated tests, pinned versions, relative paths, frozen data snapshot with checksum |

**Main accuracy result (one hour ahead, test period Oct 2023 – Dec 2024):**

| Model | Original MAE (°C) | Now MAE (°C) | Change |
|---|---|---|---|
| Persistence baseline | 0.490 | 0.490 | same (no model) |
| Linear Regression | 0.369 | 0.360 | −2.5% |
| Random Forest | 0.361 | 0.327 | −9.6% |
| Gradient Boosting | not present | **0.323** | new: 34% better than persistence |

---

## 2. Changes, A to Z

### A. Accuracy summary for live forecasts
- **Before:** `verify_live_forecasts.py` compared live forecasts only with the Open-Meteo archive. `live_forecast_evaluation.csv` was empty: none of the 14 logged forecasts had been matched.
- **Now:** every forecast is checked against two references: Met Éireann station observations and the Open-Meteo archive. Accuracy (MAE, RMSE, bias) is reported per reference and per model, and always alongside a persistence baseline.
- **Why:** an out-of-sample result on genuinely new data is stronger evidence than the historical test set alone, and comparing with real station measurements answers the proposal's Met Éireann promise.

### B. Baselines
- **Before:** persistence only ("next hour = this hour").
- **Now:** persistence plus 24-hour seasonal persistence ("same hour yesterday") in the multi-horizon experiment. In the live summary the persistence baseline is counted once per city and hour, so it isn't counted three times (once per model).
- **Why:** at 24 hours ahead plain persistence is no longer the obvious benchmark. Seasonal persistence is the standard comparison there.

### C. Calendar features
- **Before:** 12 features, none describing time of day or season.
- **Now:** 16 features. Hour of day and day of year are added as sine/cosine pairs (`hour_sin`, `hour_cos`, `doy_sin`, `doy_cos`) in `src/features/build_features.py`. The live forecast and the Spark benchmark use the same four features.
- **Why:** temperature has strong daily and yearly cycles. Encoding them as sine/cosine keeps 23:00 next to 00:00 and 31 December next to 1 January. The calendar features and tuning were added together, so the accuracy gain in section 1 comes from both; their separate effects were not measured.

### D. Dashboard (`app.py`)
- **Before:** one long page (746 lines) with a sidebar, Streamlit's built-in line and bar charts, two models, and no performance results.
- **Now:** a full redesign (dark theme, Plotly throughout) with six tabs:
  1. **Live forecast:** the next-hour forecast from all three models for the selected city, recent history, and a map of the four cities.
  2. **Climate explorer:** temperature history, monthly and daily patterns, an hour × month heatmap and a city comparison.
  3. **Model performance:** the overall comparison, a backtest explorer (predicted vs actual for any period), per-city and per-month accuracy, the horizon results, significance tests, feature importance and tuning results.
  4. **Live accuracy:** live forecasts compared with Met Éireann and Open-Meteo, for the current model version only.
  5. **Big data:** Pandas vs Spark timings and memory.
  6. **About:** method, data sources and limitations.
- A colour-blind-safe palette is shared with the report figures (`src/visualization/style.py`): each city and each model keeps the same colour on every chart, and the baselines are grey.
- **Why:** the proposal promises Plotly charts and a dashboard that shows forecasts, model comparison **and processing performance**. The original had no performance view.
- **Run it from VS Code:** a launch setting was added ("Dashboard (Streamlit)" in Run and Debug). It is local only, because `.vscode/` is in `.gitignore`.

### E. Exploratory data analysis (`src/visualization/exploratory_analysis.py`)
- **Before:** the charts covered Dublin only.
- **Now:** every chart compares all four cities: the temperature history (30-day smoothed), monthly averages, the daily cycle, an hour × month heatmap, the precipitation distribution and weather correlations. A city summary table is written to `reports/eda_city_summary.csv`.
- **Why:** the dataset and models cover four cities, so the data analysis should too. The summary shows real differences: for example, Galway has about 55% more rain per year than Dublin (1,470 vs 950 mm).

### F. Feature list defined once
- **Before:** the list of 12 features was copied by hand into `train_models.py`, `live_weather.py` and `test_saved_models.py`. If they ever differed, the live forecast would silently feed features to the model in the wrong order.
- **Now:** `FEATURE_COLUMNS` and `TARGET_COLUMN` are defined once in `build_features.py` and imported everywhere, including the Spark benchmark. A test checks that live and training features are identical.
- **Why:** removes a whole class of silent bugs.

### G. Gradient Boosting
- **Before:** not implemented, although the proposal promises it.
- **Now:** `HistGradientBoostingRegressor` is added to training, evaluation, the dashboard and the live forecasts, saved as `models/trained/gradient_boosting.joblib`.
- **Result:** the best model one and three hours ahead (MAE 0.323 °C at 1 h, 0.700 °C at 3 h). The difference from Random Forest is statistically significant at these horizons.

### H. Horizons: multi-horizon experiment (`src/models/multi_horizon.py`, new)
- **Before:** only one hour ahead, where even "no change" persistence is already very good (0.49 °C).
- **Now:** every model is trained and tested at 1, 3, 6 and 24 hours ahead.

| Horizon | Persistence | Linear Regression | Random Forest | Gradient Boosting |
|---|---|---|---|---|
| 1 h | 0.490 | 0.360 | 0.327 | **0.324** |
| 3 h | 1.222 | 0.862 | 0.713 | **0.700** |
| 6 h | 2.068 | 1.288 | **1.081** | 1.083 |
| 24 h | 1.920 | **1.760** | 1.796 | 1.862 |

(MAE in °C.)
- **Why:** "short-term forecasting" covers more than one hour. The longer horizons show where the models genuinely help and that the best model depends on the horizon: tree models win at short horizons, Linear Regression at 24 hours. At 6 hours, Random Forest and Gradient Boosting are statistically tied.

### I. Ingestion pinned to a named weather model
- **Before:** `ingestion.py` used Open-Meteo's default model. During the audit we found the default had changed since the original download: a new download differed from the original data in about 92% of rows (mean difference 0.5 °C).
- **Now:** the download asks for `ecmwf_ifs` by name and records it in the download manifest.
- **Why:** future downloads stay the same if Open-Meteo changes its default again.

### J. Java / Spark setup notes
- The README now lists the requirements (Python 3.13, Java 17+) and the extra Windows step Spark needs (`winutils.exe` and `HADOOP_HOME`). The benchmark checks for these before it starts and explains what is missing.

### K. Key statistical test: Diebold–Mariano
- **Before:** models were compared by MAE only, so it wasn't possible to say whether a difference was real or noise.
- **Now:** the Diebold–Mariano test (with the small-sample correction, computed city by city) compares each model with persistence and the top two models with each other at every horizon. Results are in `reports/multi_horizon_significance.csv` and the dashboard.
- **Example:** at 1 hour, Gradient Boosting beats Random Forest with p < 0.001. At 6 hours the two are not significantly different (p = 0.54).

### L. Live forecasting system
- **Before:** live forecasts were produced only when someone opened the dashboard. 14 had been logged in total, none verified.
- **Now:**
  - `src/models/live_forecast.py` (new): one forecasting function shared by the dashboard and the scheduled job, so both give identical predictions. Implausible values (outside −80 to 65 °C) are rejected.
  - `src/evaluation/live_cycle.py` (new): one hourly cycle. It forecasts every city with every model, logs each forecast once, then verifies past forecasts.
  - `scripts/install_live_schedule.sh` (new): installs the hourly job on macOS (launchd) or Linux (cron). The README gives the Windows Task Scheduler command. The job is installed and running on the development Mac (it runs at :05 past every hour and logs to `logs/live_cycle.log`).
  - **Model version tagging:** each forecast records a short fingerprint of the trained models (currently `fe2f63c2f5`). The accuracy summary only scores the current version. The 14 original forecasts (12-feature models) are kept and marked `legacy-12-features`.
- **Why:** several weeks of automatically collected and verified forecasts give a genuine out-of-sample test.

### M. Met Éireann client (`src/data/met_eireann.py`, new)
- Fetches hourly station observations: Dublin Airport, Cork Airport, Athenry (for Galway) and Shannon Airport (for Limerick).
- **A pitfall found and handled:** the service silently returns **Dublin Airport data** for an unknown station name. The client checks the station name in every response and rejects mismatches, so Dublin data can never be scored as Cork data.
- Missing readings ("-") are skipped. The service only keeps today and yesterday, which is why the job runs every hour.

### N. Notebooks and tests folders
- **Before:** `notebooks` and `tests` were empty **files**, not folders, so Python and pytest could not use them.
- **Now:** both are proper folders (`notebooks/.gitkeep`, `tests/__init__.py`, `tests/test_pipeline.py`), with a `pytest.ini`.

### O. Open-Meteo reproducibility: frozen data snapshot
- **Problem found in the audit:** the exact data behind all results could no longer be downloaded (see I). It survived only as an asset of release v1.0, and nothing in the code or README pointed to it or checked it.
- **Now:**
  - `data/snapshot/weather_multicity_2019_2024.parquet`: the exact dataset (210,432 hourly records, 1.5 MB), with a SHA-256 checksum in `SNAPSHOT.json`.
  - `python -m src.data.snapshot` verifies the checksum and restores the file; `--check` only verifies.
  - `validate_multicity.py` no longer overwrites the snapshot. A new download is written to `..._redownload.parquet` unless `--overwrite-snapshot` is given.
- **Checked:** restoring into a clean copy of the repository works, and features rebuilt from the snapshot match the features the models were trained on exactly.

### P. Paths made portable
- **Before:** the scalability metadata files contained absolute Windows paths (`C:\PavanDessertation\...`).
- **Now:** all saved paths are relative to the project folder, and the v1/v2 scripts write relative paths too.

### Q. Quality: automated tests (`tests/test_pipeline.py`, new)
- **Before:** none.
- **Now:** 18 tests, all passing. They check:
  - lags, rolling mean, calendar features and the target use the correct hours and never mix cities
  - hourly gaps and duplicate timestamps are rejected
  - the train/test split is chronological within each city
  - the live forecast builds exactly the same features as training
  - the Met Éireann client rejects wrong-station data and skips missing readings
  - the live accuracy summary scores models and the persistence baseline correctly
  - the Diebold–Mariano test behaves correctly
  - the data snapshot matches its checksum
  - the Spark benchmark works without the Unix-only `resource` module (as on Windows) and fails early with instructions if Hadoop's `winutils.exe` is missing

### R. Random Forest metadata bug
- **Before:** in the committed version, `train_models.py` wrote `model_metadata.json` before adding the Random Forest results, so the metadata listed only persistence and Linear Regression.
- **Now:** all models' metrics are written, together with the training and testing date ranges, the model file names and the tuned settings.

### S. Scalability experiment v3 (`src/evaluation/scalability_experiment_v3.py`, new)
- **Before (v2):** Spark took about **20 seconds at every size** while Pandas took 0.02–0.12 s, up to 2.1M rows. The comparison was unfair: Spark spent its time converting a Pandas table (30–74 s on top), with Arrow disabled, on a single simple aggregation. It did not test whether Spark helps at larger sizes.
- **Now:**
  - Both engines read the same Parquet files from disk, timed end to end (read → process → write) and also in memory.
  - Two tasks: the grouped aggregation, and the **full feature-engineering pipeline**, which Spark builds with window functions (`lag`, `lead`, rolling window).
  - Sizes from 210k to **21 million rows** (1× to 100×). Each copy of the data is a separate station, so the time-series features stay valid.
  - Peak memory is recorded for both engines.
  - At every size the outputs are cross-checked (row counts and column sums) to prove both engines computed the same thing.
  - It runs on Windows, macOS and Linux.
- **Results (re-run 3 Dec 2026 with the final 16 features):**

| Task at 21M rows | Pandas | Spark |
|---|---|---|
| Aggregation | 1.43 s | **0.69 s** (2.1× faster; Spark leads from ~2M rows) |
| Feature engineering | 24.5 s | 24.8 s (tie) |
| Peak memory, feature engineering | 9.7 GB | **6.9 GB** (29% less; Spark lower from ~5M rows) |

- **Honest reading:** on one laptop, Pandas is faster for small data because Spark has a start-up cost. Spark catches up as the data grows and uses noticeably less memory. Memory, not speed, is what limits a single machine. The figure is `reports/figures/scalability_comparison_v3.png`.

### T. Tuning (`src/models/tune_models.py`, new)
- **Before:** fixed, hand-picked model settings.
- **Now:** a randomised search (12 candidates per model) with **rolling-origin cross-validation** (`TimeSeriesSplit`, 4 folds, one-week gap), using the training period only. The test period is never touched during tuning.
- **Chosen settings:**
  - Random Forest: 300 trees, maximum depth 15, minimum 5 samples per leaf, 50% of features per split.
  - Gradient Boosting: 800 iterations, learning rate 0.05, 63 leaves, minimum 100 samples per leaf, L2 regularisation 1.0.
- Results for every candidate and fold are in `reports/tuning_results.csv`. The spread across folds is small (standard deviation ≈ 0.003 °C), so the choice is stable.

### U. Updated README
- **Before:** empty.
- **Now:** covers project purpose, setup, an 11-step pipeline table, the data snapshot, Windows notes, live evaluation and scheduling, tests, a method summary, data licences and limitations.

### V. Versions pinned (`requirements.txt`)
- **Before:** package names only, no versions; `plotly`, `scipy`, `psutil` and `pytest` were missing.
- **Now:** every package is pinned to the version that produced the results (e.g. pandas 3.1.2, scikit-learn 1.9.1, pyspark 4.3.0, streamlit 1.68.0, plotly 7.2.0).
- **Why:** saved scikit-learn models can only be loaded reliably with the same version, and the results must be reproducible.

### W. Weather API station check
See **M**. The silent Dublin fallback in the Met Éireann service would have given false accuracy results for three of the four cities without this check.

### X. eXplainability: feature importance
- **Now:** permutation importance (how much MAE rises when a feature is shuffled) for the best model at each horizon, in `reports/multi_horizon_feature_importance.csv` and the dashboard.
- **Why:** shows what the models rely on. The current temperature is the most important feature at every horizon. One hour ahead the 1-hour lag comes next; at 3 and 6 hours the hour-of-day features (`hour_sin`, `hour_cos`) move up, and at 24 hours the season (`doy_cos`) enters the top three.

### Y. Year-round evaluation by city and month
- `detailed_evaluation.py` and `plot_monthly_evaluation.py` now include Gradient Boosting and use the shared model list. Every city improved:

| City | Original best MAE (RF) | Now best MAE (GB) |
|---|---|---|
| Dublin | 0.336 | 0.303 |
| Cork | 0.376 | 0.332 |
| Galway | 0.355 | 0.321 |
| Limerick | 0.379 | 0.337 |

### Z. Zero data leakage, kept and verified
- The original feature design was already leakage-aware: lags only, a rolling mean that excludes the current hour, and a chronological split per city. All of this was kept.
- New tests now **prove** it (see Q), and tuning uses only the training period (see T), so the test period stays genuinely unseen.

---

## 3. Results from the original code that still hold

- Same data: four cities, 2019–2024, 210,432 hourly records.
- Same split: the first 80% of each city for training, the last 20% (Oct 2023 – Dec 2024) for testing.
- Same persistence baseline (0.490 °C), so old and new numbers are directly comparable.
- `clean_data.py` and `inspect_data.py` (the earlier Dublin-only stage) and scalability v1/v2 are kept for the record. They are superseded and labelled as such in the README.

## 4. Still open

1. **Live accuracy needs time.** The hourly job started on 3 Dec 2026. Collect 2–4 weeks before quoting live results. Don't retrain the models during that period: retraining changes the model version, and scoring would start again.
2. **Benchmark limits.** Spark runs in local mode on one machine, not on a cluster. The larger datasets repeat historical rows: they are workload for timing, not new observations.
3. **Met Éireann readings** are whole degrees, and the Galway and Limerick stations are about 20 km from the city centres.
4. **Merging:** all work is on the branch `dissertation-improvements`, proposed as a pull request into `main`.

## 5. How to check any of this

```bash
git diff --stat main dissertation-improvements   # every file changed
python -m src.data.snapshot --check              # data is the original data
pytest                                           # 18 tests
streamlit run app.py                             # the dashboard
```
