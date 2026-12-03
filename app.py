from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.data.live_weather import (
    fetch_hourly_weather,
    build_latest_features,
)
from src.evaluation.live_forecast_log import record_forecast
from src.models.train_models import MODEL_DIR, MODEL_FILES


# ============================================================
# 1. Paths and configuration
# ============================================================

ROOT = Path(__file__).resolve().parent
TIMEZONE = "Europe/Dublin"

HISTORY_PATH = (
    ROOT / "data" / "processed"
    / "weather_multicity_2019_2024.parquet"
)
FEATURES_PATH = (
    ROOT / "data" / "processed"
    / "weather_forecasting_features.parquet"
)

METADATA_PATH = MODEL_DIR / "model_metadata.json"
EVALUATION_PATH = ROOT / "reports" / "model_evaluation.csv"
CITY_EVALUATION_PATH = ROOT / "reports" / "evaluation_by_city.csv"
LOG_PATH = ROOT / "reports" / "live_forecast_log.csv"
SCALABILITY_PATH = ROOT / "reports" / "scalability_results_v2.csv"
SCALABILITY_METADATA_PATH = (
    ROOT / "reports" / "scalability_metadata_v2.json"
)

MODEL_PATHS = {
    name: MODEL_DIR / file_name
    for name, file_name in MODEL_FILES.items()
}


# ============================================================
# 2. Streamlit page configuration
# ============================================================

st.set_page_config(
    page_title="Weather Forecasting Platform",
    page_icon="🌦️",
    layout="wide",
)

st.title("🌦️ Weather Forecasting Platform")
st.caption(
    "Historical weather analytics, model evaluation, and "
    "one-hour-ahead temperature estimates for four Irish cities."
)


# ============================================================
# 3. Data and model loading
# ============================================================

@st.cache_data
def load_weather_data():
    history = pd.read_parquet(HISTORY_PATH)
    features = pd.read_parquet(FEATURES_PATH)

    history["time"] = pd.to_datetime(history["time"])
    features["time"] = pd.to_datetime(features["time"])

    return history, features


@st.cache_data
def load_metadata():
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def load_model(model_path):
    return joblib.load(str(model_path))


# ============================================================
# 4. Validate required files and columns
# ============================================================

required_paths = [
    HISTORY_PATH,
    FEATURES_PATH,
    METADATA_PATH,
]

missing_paths = [
    path for path in required_paths
    if not path.exists()
]

if missing_paths:
    st.error("The following required project files are missing:")
    for path in missing_paths:
        st.write(f"- {path}")
    st.stop()

try:
    history, features = load_weather_data()
    metadata = load_metadata()
except Exception as exc:
    st.error(f"Could not load project data: {exc}")
    st.stop()

feature_columns = metadata.get("features", [])
target_column = metadata.get(
    "target",
    "target_temperature_next_hour",
)

required_feature_data_columns = [
    "time",
    "location",
    *feature_columns,
    target_column,
]

missing_columns = [
    column for column in required_feature_data_columns
    if column not in features.columns
]

if missing_columns:
    st.error(
        "The feature dataset does not match the saved model metadata. "
        f"Missing columns: {missing_columns}"
    )
    st.stop()

if not {"time", "location", "temperature_2m"}.issubset(
    history.columns
):
    st.error(
        "The historical dataset must contain time, location, "
        "and temperature_2m."
    )
    st.stop()

cities = sorted(history["location"].dropna().unique().tolist())

if not cities:
    st.error("No cities were found in the historical dataset.")
    st.stop()

available_models = [
    name for name, path in MODEL_PATHS.items()
    if path.exists()
]

if not available_models:
    st.error("No saved forecasting models were found.")
    st.stop()


# ============================================================
# 5. Sidebar controls
# ============================================================

st.sidebar.header("Dashboard controls")

selected_city = st.sidebar.selectbox(
    "Select city",
    cities,
)

selected_model = st.sidebar.selectbox(
    "Main forecast model",
    available_models,
)

history_days = st.sidebar.selectbox(
    "Historical chart range",
    [7, 30, 90, 365],
    index=1,
    format_func=lambda days: f"Last {days} days",
)


# ============================================================
# 6. Live one-hour-ahead forecasting
# ============================================================

st.divider()
st.header("Live one-hour-ahead temperature forecast")

st.caption(
    "Recent hourly weather data is retrieved from the Open-Meteo "
    "Forecast API. All saved machine-learning models are evaluated "
    "on the same feature row. API values may be modelled estimates "
    "rather than direct weather-station observations."
)

if st.button("Refresh live forecast", type="primary"):

    try:
        with st.spinner(
            "Fetching hourly data and generating model predictions..."
        ):

            # Fetch hourly data for the selected city.
            live_data = fetch_hourly_weather(selected_city)

            if live_data.empty:
                raise ValueError(
                    "The weather API returned no hourly data."
                )

            # The live service is expected to return Irish local
            # wall-clock timestamps without timezone information.
            now_local = datetime.now(
                ZoneInfo(TIMEZONE)
            ).replace(tzinfo=None)

            current_hour = pd.Timestamp(now_local).floor("h")

            eligible_data = live_data.loc[
                live_data["time"] <= current_hour
            ].copy()

            if eligible_data.empty:
                raise ValueError(
                    "No eligible hourly weather record was returned."
                )

            input_time = pd.Timestamp(
                eligible_data["time"].max()
            )

            # Generate the features required by the trained models.
            live_features = build_latest_features(eligible_data)

            if len(live_features) != 1:
                raise ValueError(
                    "Expected exactly one live feature row, but "
                    f"received {len(live_features)}."
                )

            missing_live_features = [
                column for column in feature_columns
                if column not in live_features.columns
            ]

            if missing_live_features:
                raise ValueError(
                    "Live feature generation is missing columns: "
                    f"{missing_live_features}"
                )

            # Keep the exact feature ordering used during training.
            live_features = live_features[feature_columns]

            if live_features.isna().any().any():
                raise ValueError(
                    "The live feature row contains missing values."
                )

            # Generate every available model's prediction from the
            # same feature row and same target hour.
            live_predictions = {}

            for model_name in available_models:
                model = load_model(MODEL_PATHS[model_name])

                model_prediction = float(
                    model.predict(live_features)[0]
                )

                if not (-80 <= model_prediction <= 65):
                    raise ValueError(
                        f"{model_name} returned an implausible "
                        f"temperature: {model_prediction:.2f} °C"
                    )

                live_predictions[model_name] = model_prediction

            # Every model predicts the hour after the input hour.
            target_time = input_time + pd.Timedelta(hours=1)

            # The selected model controls the main metric displayed.
            prediction = live_predictions[selected_model]

        # ----------------------------------------------------
        # Save every model prediction for the same target hour.
        # This runs only when the button is clicked.
        # ----------------------------------------------------

        saved_models = []
        logging_errors = []

        for model_name, model_prediction in live_predictions.items():
            try:
                record_forecast(
                    city=selected_city,
                    model=model_name,
                    input_time=input_time,
                    target_time=target_time,
                    predicted_temperature=model_prediction,
                    data_source="Open-Meteo Forecast API",
                )
                saved_models.append(model_name)

            except Exception as log_exc:
                logging_errors.append(
                    f"{model_name}: {log_exc}"
                )

        # ----------------------------------------------------
        # Display the selected model's forecast.
        # ----------------------------------------------------

        prediction_col, details_col = st.columns([1, 2])

        with prediction_col:
            st.metric(
                f"{selected_model} prediction",
                f"{prediction:.2f} °C",
            )

        with details_col:
            st.write(f"**City:** {selected_city}")
            st.write(f"**Selected model:** {selected_model}")
            st.write(
                f"**Input hour (Irish local time):** "
                f"{input_time:%Y-%m-%d %H:%M}"
            )
            st.write(
                f"**Target hour (Irish local time):** "
                f"{target_time:%Y-%m-%d %H:%M}"
            )
            st.write("**Weather source:** Open-Meteo Forecast API")

        # Display predictions side by side for comparison.
        st.subheader("Model predictions for the same target hour")

        comparison_data = pd.DataFrame([
            {
                "Model": model_name,
                "Predicted temperature (°C)": model_prediction,
                "City": selected_city,
                "Target hour": target_time.strftime(
                    "%Y-%m-%d %H:%M"
                ),
            }
            for model_name, model_prediction
            in live_predictions.items()
        ])

        st.dataframe(
            comparison_data,
            hide_index=True,
            width="stretch",
        )

        if saved_models:
            st.success(
                "Forecast records saved for: "
                + ", ".join(saved_models)
                + f". Log: {LOG_PATH}"
            )

        if logging_errors:
            st.warning(
                "Some predictions were generated but could not be logged:\n"
                + "\n".join(logging_errors)
            )

        st.info(
            "These are machine-learning estimates, not verified "
            "observations. Live accuracy can only be calculated after "
            "matching predictions with reference temperatures for "
            "the same city and target hour."
        )

    except Exception as exc:
        st.error(f"Could not generate the live forecast: {exc}")

else:
    st.info(
        "Choose a city and main forecast model in the sidebar, "
        "then click Refresh live forecast."
    )


# ============================================================
# 7. Historical weather overview
# ============================================================

city_history = (
    history.loc[history["location"] == selected_city]
    .sort_values("time")
    .copy()
)

if city_history.empty:
    st.warning("No historical records are available for this city.")
    st.stop()

latest_observation = city_history.iloc[-1]
latest_time = pd.Timestamp(latest_observation["time"])

chart_start = latest_time - pd.Timedelta(days=history_days)

chart_history = city_history.loc[
    city_history["time"] >= chart_start,
    ["time", "temperature_2m"],
].dropna()

st.divider()
st.header(f"Historical weather overview — {selected_city}")

st.caption(
    "This section uses archived weather data from 2019–2024. "
    "It does not represent current weather conditions."
)

metric1, metric2, metric3 = st.columns(3)

metric1.metric(
    "Latest archived temperature",
    f"{latest_observation['temperature_2m']:.1f} °C",
)

metric2.metric(
    f"Average temperature — selected {history_days} days",
    (
        f"{chart_history['temperature_2m'].mean():.1f} °C"
        if not chart_history.empty
        else "Unavailable"
    ),
)

metric3.metric(
    "Historical observations",
    f"{len(city_history):,}",
)

st.subheader(
    f"Historical temperature — last {history_days} days"
)

if not chart_history.empty:
    history_figure = px.line(
        chart_history,
        x="time",
        y="temperature_2m",
        labels={
            "time": "Time",
            "temperature_2m": "Temperature (°C)",
        },
    )
    history_figure.update_layout(hovermode="x unified")
    st.plotly_chart(history_figure, width="stretch")
else:
    st.info("There are no temperatures to plot for this period.")


# ============================================================
# 8. Historical prediction replay
# ============================================================

st.divider()
st.header("Historical prediction replay")

st.caption(
    "This applies the selected model to the last eligible feature "
    "row in the archived dataset. It is not a current forecast."
)

city_features = (
    features.loc[features["location"] == selected_city]
    .sort_values("time")
    .dropna(subset=feature_columns)
)

if city_features.empty:
    st.warning(
        "No complete historical feature row is available for this city."
    )
else:
    latest_features = city_features.iloc[-1]
    historical_input = latest_features[feature_columns]

    if not historical_input.notna().all():
        st.warning(
            "The latest historical feature row contains missing values."
        )
    else:
        try:
            historical_model = load_model(
                MODEL_PATHS[selected_model]
            )

            model_input = pd.DataFrame(
                [historical_input.to_dict()],
                columns=feature_columns,
            )

            historical_prediction = float(
                historical_model.predict(model_input)[0]
            )

            historical_input_time = pd.Timestamp(
                latest_features["time"]
            )
            historical_target_time = (
                historical_input_time + pd.Timedelta(hours=1)
            )

            prediction_col, details_col = st.columns(2)

            with prediction_col:
                st.metric(
                    "Historical replay prediction",
                    f"{historical_prediction:.2f} °C",
                )

            with details_col:
                st.write(f"**City:** {selected_city}")
                st.write(f"**Model:** {selected_model}")
                st.write(
                    f"**Historical input hour:** "
                    f"{historical_input_time:%Y-%m-%d %H:%M}"
                )
                st.write(
                    f"**Historical target hour:** "
                    f"{historical_target_time:%Y-%m-%d %H:%M}"
                )

        except Exception as exc:
            st.error(
                f"Historical prediction replay failed: {exc}"
            )


# ============================================================
# 9. Overall historical model evaluation
# ============================================================

st.divider()
st.header("Historical model evaluation")

st.caption(
    "These metrics come from the historical chronological test set. "
    "They are not measurements of live forecast accuracy."
)

if EVALUATION_PATH.exists():
    try:
        evaluation = pd.read_csv(EVALUATION_PATH)
        expected_columns = {"model", "MAE", "RMSE"}

        if expected_columns.issubset(evaluation.columns):
            st.subheader("Overall model comparison")

            st.dataframe(
                evaluation.round(4),
                hide_index=True,
                width="stretch",
            )

            metric_choice = st.selectbox(
                "Metric to compare",
                ["MAE", "RMSE"],
                key="overall_metric_choice",
            )

            overall_figure = px.bar(
                evaluation.sort_values(metric_choice),
                x="model",
                y=metric_choice,
                text_auto=".3f",
                labels={
                    "model": "Model",
                    metric_choice: f"{metric_choice} (°C)",
                },
            )
            st.plotly_chart(overall_figure, width="stretch")

            baseline_rows = evaluation[
                evaluation["model"] == "Persistence baseline"
            ]
            ml_rows = evaluation[
                evaluation["model"] != "Persistence baseline"
            ]

            if not baseline_rows.empty and not ml_rows.empty:
                baseline_mae = float(
                    baseline_rows.iloc[0]["MAE"]
                )
                best_row = ml_rows.loc[ml_rows["MAE"].idxmin()]
                best_mae = float(best_row["MAE"])

                if baseline_mae > 0:
                    improvement = (
                        (baseline_mae - best_mae)
                        / baseline_mae
                        * 100
                    )

                    st.metric(
                        f"Best model ({best_row['model']}) MAE "
                        "reduction vs baseline",
                        f"{improvement:.1f}%",
                    )

        else:
            st.warning(
                "The evaluation report is missing model, MAE, or RMSE."
            )

    except Exception as exc:
        st.warning(f"Could not read model evaluation: {exc}")
else:
    st.info("The model evaluation report was not found.")


# ============================================================
# 10. Historical evaluation by city
# ============================================================

if CITY_EVALUATION_PATH.exists():
    try:
        city_evaluation = pd.read_csv(CITY_EVALUATION_PATH)

        if "city" not in city_evaluation.columns:
            if "location" in city_evaluation.columns:
                city_evaluation = city_evaluation.rename(
                    columns={"location": "city"}
                )

        expected_city_columns = {
            "city", "model", "MAE", "RMSE"
        }

        if expected_city_columns.issubset(
            city_evaluation.columns
        ):
            st.subheader("Historical performance by city")

            city_metric = st.selectbox(
                "City-level metric",
                ["MAE", "RMSE"],
                key="city_metric_choice",
            )

            city_figure = px.bar(
                city_evaluation,
                x="city",
                y=city_metric,
                color="model",
                barmode="group",
                labels={
                    "city": "City",
                    "model": "Model",
                    city_metric: f"{city_metric} (°C)",
                },
            )
            st.plotly_chart(city_figure, width="stretch")

        else:
            st.warning(
                "The city evaluation report is missing expected columns."
            )

    except Exception as exc:
        st.warning(
            f"Could not read city-level evaluation: {exc}"
        )


# ============================================================
# 11. Data-processing performance (Pandas vs Spark)
# ============================================================

st.divider()
st.header("Data-processing performance: Pandas vs Apache Spark")

if SCALABILITY_PATH.exists():
    try:
        scalability = pd.read_csv(SCALABILITY_PATH)

        st.caption(
            "Median time of a grouped weather aggregation as the "
            "dataset is scaled. Larger sizes repeat historical rows to "
            "create a heavier workload; they are not new observations."
        )

        timing_columns = {
            "aggregation_median_seconds": "Aggregation (median)",
            "dataframe_creation_seconds": "DataFrame creation",
        }
        timing_choice = st.selectbox(
            "Timing to compare",
            list(timing_columns),
            format_func=timing_columns.get,
            key="scalability_timing_choice",
        )
        log_scale = st.checkbox(
            "Logarithmic time axis",
            value=True,
            key="scalability_log_scale",
        )

        scalability_figure = px.line(
            scalability,
            x="records",
            y=timing_choice,
            color="engine",
            markers=True,
            log_y=log_scale,
            labels={
                "records": "Records processed",
                "engine": "Engine",
                timing_choice: "Seconds",
            },
        )
        st.plotly_chart(scalability_figure, width="stretch")

        st.dataframe(
            scalability,
            hide_index=True,
            width="stretch",
        )

        if SCALABILITY_METADATA_PATH.exists():
            with open(
                SCALABILITY_METADATA_PATH, "r", encoding="utf-8"
            ) as file:
                scalability_metadata = json.load(file)

            with st.expander("Experiment set-up and limitations"):
                st.write(
                    f"**Spark:** {scalability_metadata.get('spark_version')} "
                    f"({scalability_metadata.get('spark_master')}), "
                    f"**Python:** {scalability_metadata.get('python_version')}, "
                    f"**Platform:** {scalability_metadata.get('platform')}"
                )
                st.write(scalability_metadata.get("timing_method", ""))
                for limitation in scalability_metadata.get(
                    "limitations", []
                ):
                    st.write(f"- {limitation}")

    except Exception as exc:
        st.warning(f"Could not display scalability results: {exc}")
else:
    st.info(
        "No scalability results found. Run "
        "`python -m src.evaluation.scalability_experiment_v2`."
    )


# ============================================================
# 12. Recent live forecast log
# ============================================================

st.divider()
st.header("Live forecast records")

if LOG_PATH.exists():
    try:
        live_log = pd.read_csv(LOG_PATH)

        if live_log.empty:
            st.info("No live forecasts have been recorded yet.")
        else:
            st.caption(
                "Saved predictions are listed below. Reference "
                "temperatures remain blank until verification succeeds."
            )

            display_columns = [
                column for column in [
                    "city",
                    "model",
                    "forecast_created_utc",
                    "input_time_local",
                    "target_time_local",
                    "predicted_temperature_c",
                    "reference_temperature_c",
                    "data_source",
                ]
                if column in live_log.columns
            ]

            st.dataframe(
                live_log[display_columns].tail(30),
                hide_index=True,
                width="stretch",
            )

    except Exception as exc:
        st.warning(
            f"Could not display the live forecast log: {exc}"
        )
else:
    st.info(
        "No forecast log exists yet. Click Refresh live forecast "
        "to generate and record predictions."
    )


# ============================================================
# 13. About this platform
# ============================================================

with st.expander("About this platform and its limitations"):
    st.write(
        "Historical analysis uses hourly weather data for Dublin, "
        "Cork, Galway, and Limerick covering 2019–2024."
    )

    st.write(
        "The live forecast section requests recent hourly data from "
        "the Open-Meteo Forecast API and applies every available saved "
        "machine-learning model to the same feature row."
    )

    st.write(
        "API values for past hours may be modelled estimates rather "
        "than direct weather-station observations. Live predictions "
        "must be matched with a suitable reference for the same city "
        "and target hour before live accuracy can be calculated."
    )

st.caption("MSc research project — Weather Forecasting Platform")
