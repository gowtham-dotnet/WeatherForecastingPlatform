"""
Weather Forecasting Platform — Streamlit dashboard.

Run:  streamlit run app.py
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from src.data.live_weather import CITIES as CITY_COORDINATES
from src.data.met_eireann import STATION_LABELS, fetch_observations
from src.evaluation.live_forecast_log import LOG_PATH, record_forecast
from src.features.build_features import FEATURE_COLUMNS, TARGET_COLUMN
from src.models.live_forecast import (
    current_model_version,
    forecast_city,
    load_models,
)
from src.models.train_models import chronological_split
from src.visualization.style import (
    CITIES,
    DARK,
    MODELS,
    SEQUENTIAL_BLUE,
    color_map,
)


# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
HISTORY_PATH = ROOT / "data" / "processed" / "weather_multicity_2019_2024.parquet"
FEATURES_PATH = ROOT / "data" / "processed" / "weather_forecasting_features.parquet"
METADATA_PATH = ROOT / "models" / "trained" / "model_metadata.json"
BEST_PARAMS_PATH = ROOT / "models" / "trained" / "best_params.json"

PATHS = {
    "evaluation": REPORTS / "model_evaluation.csv",
    "by_city": REPORTS / "evaluation_by_city.csv",
    "by_month": REPORTS / "evaluation_by_month.csv",
    "horizon": REPORTS / "multi_horizon_evaluation.csv",
    "significance": REPORTS / "multi_horizon_significance.csv",
    "importance": REPORTS / "multi_horizon_feature_importance.csv",
    "tuning": REPORTS / "tuning_results.csv",
    "scalability": REPORTS / "scalability_results_v3.csv",
    "scalability_meta": REPORTS / "scalability_metadata_v3.json",
    "live_eval": REPORTS / "live_forecast_evaluation.csv",
    "eda_summary": REPORTS / "eda_city_summary.csv",
}

VARIABLES = {
    "temperature_2m": ("Temperature", "°C"),
    "relative_humidity_2m": ("Relative humidity", "%"),
    "precipitation": ("Precipitation", "mm"),
    "wind_speed_10m": ("Wind speed", "km/h"),
}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

COLORS = color_map(DARK)
MUTED = DARK["muted"]


# ============================================================
# Page, theme and styling
# ============================================================

st.set_page_config(
    page_title="Weather Forecasting Platform",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

pio.templates["weather_dark"] = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=DARK["text"], size=13),
        colorway=DARK["series"],
        xaxis=dict(gridcolor=DARK["grid"], zeroline=False,
                   linecolor=DARK["grid"], tickcolor=DARK["grid"]),
        yaxis=dict(gridcolor=DARK["grid"], zeroline=False,
                   linecolor=DARK["grid"], tickcolor=DARK["grid"]),
        hoverlabel=dict(bgcolor="#2a2a2a", bordercolor="#3a3a3a",
                        font=dict(color=DARK["text"])),
        legend=dict(orientation="h", yanchor="bottom", y=1.01,
                    xanchor="left", x=0, title_text=""),
        margin=dict(l=10, r=10, t=74, b=10),
        # Title in its own row at the very top; legend sits below it.
        title=dict(font=dict(size=15), x=0, xanchor="left",
                   yref="container", y=0.985, yanchor="top"),
    )
)
pio.templates.default = "weather_dark"

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; padding-bottom: 3rem;}
    .hero {
        background: linear-gradient(120deg, #0e3d7e 0%, #1b64be 45%, #00a888 100%);
        border-radius: 18px; padding: 26px 30px 22px; margin-bottom: 18px;
        box-shadow: 0 10px 30px rgba(0,0,0,.35);
    }
    .hero h1 {color: #fff; font-size: 2.05rem; margin: 0 0 4px; font-weight: 700;
              padding: 0;}
    .hero p {color: rgba(255,255,255,.88); margin: 0; font-size: 1.0rem;
             max-width: 900px;}
    .hero .tags span {
        display: inline-block; margin: 12px 8px 0 0; padding: 3px 11px;
        border-radius: 999px; background: rgba(255,255,255,.16);
        color: #fff; font-size: .78rem; letter-spacing: .02em;
    }
    .kpi {
        background: #222; border: 1px solid #2e2e2e; border-radius: 14px;
        padding: 14px 16px; height: 100%;
    }
    .kpi .label {color: #9c9c9c; font-size: .76rem; text-transform: uppercase;
                 letter-spacing: .05em;}
    .kpi .value {color: #efefef; font-size: 1.55rem; font-weight: 700;
                 margin-top: 2px; line-height: 1.25;}
    .kpi .value.text {font-size: 1.2rem; padding: 4px 0 3px;}
    .kpi .sub {color: #9c9c9c; font-size: .82rem; margin-top: 2px;}
    .kpi .good {color: #0aac23;}
    .city-card {
        background: #222; border: 1px solid #2e2e2e; border-radius: 14px;
        padding: 14px 16px; border-top: 4px solid var(--accent);
    }
    .city-card .name {font-weight: 700; font-size: 1.05rem; color: #efefef;}
    .city-card .now {font-size: 2.0rem; font-weight: 700; color: #efefef;
                     line-height: 1.15; margin-top: 4px;}
    .city-card .next {color: #efefef; font-size: .95rem; margin-top: 2px;}
    .city-card .meta {color: #9c9c9c; font-size: .78rem; margin-top: 6px;}
    .section-note {color: #9c9c9c; font-size: .88rem; margin: -4px 0 10px;}
    div[data-baseweb="tab-list"] {gap: 6px;}
    button[data-baseweb="tab"] {
        background: #222; border-radius: 10px 10px 0 0; padding: 8px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi(column, label, value, sub="", sub_class=""):
    value_class = "value text" if any(c.isalpha() for c in value) \
        and not value.endswith(("°C", "×", "%")) else "value"
    column.markdown(
        f'<div class="kpi"><div class="label">{label}</div>'
        f'<div class="{value_class}">{value}</div>'
        f'<div class="sub {sub_class}">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def note(text):
    st.markdown(f'<div class="section-note">{text}</div>',
                unsafe_allow_html=True)


def chart(figure, height=420):
    figure.update_layout(height=height, legend_title_text="")
    st.plotly_chart(figure, width="stretch",
                    config={"displaylogo": False})


RECORD_TICKS = dict(
    tickvals=[2e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2e7],
    ticktext=["200k", "500k", "1M", "2M", "5M", "10M", "20M"],
)
SECOND_TICKS = dict(tickvals=[0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20])


def model_color(name):
    return COLORS.get(name, MUTED)


# ============================================================
# Data loading (cached)
# ============================================================

@st.cache_data
def read_csv(path):
    return pd.read_csv(path) if Path(path).exists() else None


@st.cache_data
def read_json(path):
    if not Path(path).exists():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data
def load_history():
    history = pd.read_parquet(HISTORY_PATH)
    history["time"] = pd.to_datetime(history["time"])
    return history


@st.cache_data
def load_test_features():
    features = pd.read_parquet(FEATURES_PATH)
    features["time"] = pd.to_datetime(features["time"])
    _, test = chronological_split(features)
    return test


@st.cache_resource
def cached_models():
    return load_models()


@st.cache_data(ttl=900, show_spinner=False)
def live_forecast(city):
    return forecast_city(city, cached_models())


@st.cache_data(ttl=900, show_spinner=False)
def station_observations(city):
    frames = [fetch_observations(city, day) for day in ("yesterday", "today")]
    return pd.concat(frames, ignore_index=True)


for required in [HISTORY_PATH, FEATURES_PATH, METADATA_PATH]:
    if not required.exists():
        st.error(f"Missing required file: {required.relative_to(ROOT)}. "
                 "Run the pipeline in the README first.")
        st.stop()

models = cached_models()
metadata = read_json(METADATA_PATH)
if metadata.get("features") != FEATURE_COLUMNS or not models:
    st.error("Saved models are missing or were trained on different "
             "features. Run `python -m src.models.train_models`.")
    st.stop()

history = load_history()
evaluation = read_csv(PATHS["evaluation"])
horizons = read_csv(PATHS["horizon"])
scalability = read_csv(PATHS["scalability"])
live_eval = read_csv(PATHS["live_eval"])
available_models = [m for m in MODELS if m in models]
best_model = (
    evaluation[evaluation["model"].isin(available_models)]
    .sort_values("MAE")["model"].iloc[0]
    if evaluation is not None else available_models[0]
)


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:
    st.markdown("### 🌦️ Controls")
    selected_city = st.selectbox("City", CITIES)
    selected_model = st.selectbox(
        "Headline model", available_models,
        index=available_models.index(best_model),
        help="Used for the city cards and the map.",
    )
    if st.button("↻ Refresh live data", width="stretch"):
        live_forecast.clear()
        station_observations.clear()
    st.divider()
    st.caption(
        "**Training period:** "
        f"{metadata['training_period'][0][:10]} → "
        f"{metadata['training_period'][1][:10]}  \n"
        "**Test period:** "
        f"{metadata['testing_period'][0][:10]} → "
        f"{metadata['testing_period'][1][:10]}  \n\n"
        "**Data:** Open-Meteo (CC BY 4.0) · Met Éireann (CC BY 4.0)"
    )


# ============================================================
# Hero banner and headline figures
# ============================================================

st.markdown(
    """
    <div class="hero">
      <h1>Weather Forecasting Platform</h1>
      <p>Short-term temperature forecasting for Dublin, Cork, Galway and
      Limerick: machine learning on six years of hourly data, checked
      live against Met Éireann stations, with a Pandas vs Apache Spark
      scalability study.</p>
      <div class="tags">
        <span>210,432 hourly records</span><span>4 cities · 2019–2024</span>
        <span>3 ML models + 2 baselines</span><span>1–24 h horizons</span>
        <span>Spark up to 21M rows</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
if evaluation is not None:
    persistence_mae = float(evaluation.loc[
        evaluation["model"] == "Persistence baseline", "MAE"].iloc[0])
    best_row = evaluation.loc[evaluation["model"] == best_model].iloc[0]
    kpi(k1, "Best 1-hour model", best_model,
        f"MAE {best_row['MAE']:.3f} °C · RMSE {best_row['RMSE']:.3f} °C")
    kpi(k2, "Error vs persistence",
        f"−{(1 - best_row['MAE'] / persistence_mae) * 100:.1f}%",
        f"persistence MAE {persistence_mae:.3f} °C", "good")
if horizons is not None:
    for column, hours in [(k3, 6), (k4, 24)]:
        row = horizons[horizons["horizon_hours"] == hours] \
            .sort_values("MAE").iloc[0]
        kpi(column, f"{hours}-hour forecast", f"{row['MAE']:.2f} °C",
            f"MAE · {row['model']}")
if scalability is not None:
    aggregation = scalability[
        (scalability["workload"] == "aggregation")
        & (scalability["mode"] == "end-to-end")
        & (scalability["status"] == "ok")
    ]
    top = aggregation["records"].max()
    at_top = aggregation[aggregation["records"] == top].set_index("engine")
    speedup = (at_top.loc["Pandas", "median_seconds"]
               / at_top.loc["PySpark", "median_seconds"])
    kpi(k5, "Spark speed-up", f"{speedup:.1f}×",
        f"aggregation at {top / 1e6:.0f}M rows", "good")

st.write("")

(tab_live, tab_climate, tab_models, tab_accuracy,
 tab_bigdata, tab_about) = st.tabs([
    "🌤️ Live forecast", "🗺️ Climate explorer", "🧠 Model performance",
    "🎯 Live accuracy", "⚡ Big data", "ℹ️ About",
])


# ============================================================
# Tab 1: Live forecast
# ============================================================

with tab_live:
    forecasts, errors = {}, {}
    with st.spinner("Fetching the latest hourly data…"):
        for city in CITIES:
            try:
                forecasts[city] = live_forecast(city)
            except Exception as exc:
                errors[city] = str(exc)

    cards = st.columns(len(CITIES))
    for column, city in zip(cards, CITIES):
        if city not in forecasts:
            column.error(f"{city}: {errors.get(city)}")
            continue
        forecast = forecasts[city]
        predicted = forecast.predictions[selected_model]
        change = predicted - forecast.input_temperature
        arrow = "▲" if change > 0.05 else "▼" if change < -0.05 else "▶"
        column.markdown(
            f'<div class="city-card" style="--accent:{COLORS[city]}">'
            f'<div class="name">{city}</div>'
            f'<div class="now">{forecast.input_temperature:.1f} °C</div>'
            f'<div class="next">{arrow} {predicted:.1f} °C at '
            f'{forecast.target_time:%H:%M} ({change:+.1f})</div>'
            f'<div class="meta">{selected_model} · input hour '
            f'{forecast.input_time:%d %b %H:%M}</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    map_col, chart_col = st.columns([1, 2])

    with map_col:
        if forecasts:
            map_rows = pd.DataFrame([
                {
                    "city": city,
                    "lat": CITY_COORDINATES[city]["latitude"],
                    "lon": CITY_COORDINATES[city]["longitude"],
                    "now": f.input_temperature,
                    "next": f.predictions[selected_model],
                    "label": f"{city}  {f.predictions[selected_model]:.1f}°",
                }
                for city, f in forecasts.items()
            ])
            figure = px.scatter_map(
                map_rows, lat="lat", lon="lon", color="city",
                color_discrete_map=COLORS, text="label",
                hover_data={"now": ":.1f", "next": ":.1f",
                            "lat": False, "lon": False, "label": False},
                zoom=5.6, center={"lat": 52.95, "lon": -7.7},
                map_style="carto-darkmatter-nolabels",
            )
            # Dublin's label goes left so it stays inside the map.
            figure.for_each_trace(lambda t: t.update(
                textposition="top left" if t.name == "Dublin"
                else "top right"))
            figure.update_traces(marker=dict(size=18),
                                 textfont=dict(color=DARK["text"], size=13))
            figure.update_layout(showlegend=False,
                                 margin=dict(l=0, r=0, t=0, b=0))
            chart(figure, height=470)

    with chart_col:
        if selected_city in forecasts:
            forecast = forecasts[selected_city]
            recent = forecast.hourly_data.tail(72)
            upcoming = forecast.upcoming.head(24)

            figure = go.Figure()
            figure.add_trace(go.Scatter(
                x=recent["time"], y=recent["temperature_2m"],
                name="Recent hours (Open-Meteo)", mode="lines",
                # Neutral ink: colour in this chart identifies models.
                line=dict(color=DARK["text"], width=2.5),
            ))
            if not upcoming.empty:
                figure.add_trace(go.Scatter(
                    x=pd.concat([recent["time"].tail(1), upcoming["time"]]),
                    y=pd.concat([recent["temperature_2m"].tail(1),
                                 upcoming["temperature_2m"]]),
                    name="Open-Meteo weather model, next 24 h",
                    mode="lines",
                    line=dict(color=MUTED, width=2, dash="dot"),
                ))
            try:
                observed = station_observations(selected_city)
                observed = observed[observed["time"] >= recent["time"].min()]
                if not observed.empty:
                    figure.add_trace(go.Scatter(
                        x=observed["time"], y=observed["temperature_c"],
                        name=f"Met Éireann, {STATION_LABELS[selected_city]}",
                        mode="markers",
                        marker=dict(color=MUTED, size=8,
                                    symbol="circle-open",
                                    line=dict(width=1.5)),
                    ))
            except Exception:
                pass  # station data is context only
            for name, value in forecast.predictions.items():
                figure.add_trace(go.Scatter(
                    x=[forecast.target_time], y=[value],
                    name=f"{name}: {value:.2f} °C", mode="markers",
                    marker=dict(color=COLORS[name], size=14, symbol="diamond",
                                line=dict(color=DARK["surface"], width=2)),
                ))
            figure.add_vline(x=forecast.input_time, line_width=1,
                             line_dash="dash", line_color=MUTED)
            figure.update_layout(
                title=f"{selected_city}: last 72 hours and next-hour forecasts",
                hovermode="x unified", yaxis_title="°C",
                legend=dict(y=-0.18, yanchor="top"),
                margin=dict(t=40, b=10),
            )
            chart(figure, height=470)

    if forecasts:
        left, right = st.columns([3, 1])
        with left:
            note("Every saved model predicts the next hour from the same "
                 "feature row. Hollow circles are independent Met Éireann "
                 "station readings (whole degrees). The dotted line is "
                 "Open-Meteo's own numerical weather forecast, for context.")
        with right:
            if st.button("📝 Log these forecasts", type="primary",
                         width="stretch"):
                written = 0
                for city, f in forecasts.items():
                    for name, value in f.predictions.items():
                        written += bool(record_forecast(
                            city=city, model=name,
                            input_time=f.input_time,
                            target_time=f.target_time,
                            predicted_temperature=value,
                            input_temperature=f.input_temperature,
                            skip_duplicates=True,
                            model_version=f.model_version,
                        ))
                st.success(f"Logged {written} new forecast(s).")


# ============================================================
# Tab 2: Climate explorer
# ============================================================

with tab_climate:
    controls = st.columns([2, 1, 1])
    chosen_cities = controls[0].multiselect(
        "Cities", CITIES, default=CITIES, key="climate_cities")
    variable = controls[1].selectbox(
        "Variable", list(VARIABLES), format_func=lambda v: VARIABLES[v][0])
    smoothing = controls[2].select_slider(
        "Smoothing", options=[1, 7, 30, 90], value=30,
        format_func=lambda d: "daily" if d == 1 else f"{d}-day")
    var_label, unit = VARIABLES[variable]
    chosen_cities = [c for c in CITIES if c in chosen_cities] or CITIES
    how = "sum" if variable == "precipitation" else "mean"

    daily = (
        history[history["location"].isin(chosen_cities)]
        .set_index("time").groupby("location")[variable]
        .resample("D").agg(how).reset_index()
    )
    daily[variable] = (
        daily.groupby("location")[variable]
        .transform(lambda s: s.rolling(smoothing, center=True,
                                       min_periods=1).mean())
    )
    figure = px.line(
        daily, x="time", y=variable, color="location",
        color_discrete_map=COLORS, category_orders={"location": CITIES},
        labels={"time": "", variable: unit, "location": "City"},
        title=f"Daily {var_label.lower()}"
              + ("" if smoothing == 1 else f", {smoothing}-day smoothed"),
    )
    figure.update_traces(line=dict(width=1.8))
    figure.update_layout(hovermode="x unified")
    figure.update_xaxes(
        rangeslider=dict(visible=True, thickness=0.06),
        rangeselector=dict(
            bgcolor="#222", activecolor="#1b64be",
            x=1, xanchor="right", y=1.01, yanchor="bottom",
            buttons=[dict(count=3, label="3M", step="month"),
                     dict(count=1, label="1Y", step="year"),
                     dict(step="all", label="All")]),
    )
    chart(figure, height=480)

    heat_col, box_col = st.columns(2)
    with heat_col:
        city_rows = history[history["location"] == selected_city]
        grid = (
            city_rows.assign(hour=city_rows["time"].dt.hour,
                             month=city_rows["time"].dt.month_name().str[:3])
            .pivot_table(index="hour", columns="month", values=variable,
                         aggfunc="mean")[MONTHS]
        )
        figure = px.imshow(
            grid, origin="lower", aspect="auto",
            color_continuous_scale=SEQUENTIAL_BLUE,
            labels=dict(x="", y="Hour of day", color=unit),
            title=f"{selected_city}: {var_label.lower()} by hour and month",
        )
        figure.update_traces(
            xgap=2, ygap=2,
            hovertemplate="%{x}, %{y}:00 → %{z:.2f}<extra></extra>")
        chart(figure, height=440)
    with box_col:
        monthly = (
            history[history["location"].isin(chosen_cities)]
            .assign(month=lambda d: d["time"].dt.to_period("M"))
            .groupby(["location", "month"])[variable].agg(how)
            .reset_index()
        )
        monthly["calendar_month"] = monthly["month"].dt.month
        figure = px.box(
            monthly, x="calendar_month", y=variable, color="location",
            color_discrete_map=COLORS, category_orders={"location": CITIES},
            labels={"calendar_month": "", variable: unit, "location": "City"},
            title=f"Year-to-year spread of monthly {var_label.lower()}",
        )
        figure.update_xaxes(tickvals=list(range(1, 13)), ticktext=MONTHS)
        chart(figure, height=440)

    summary = read_csv(PATHS["eda_summary"])
    if summary is not None:
        with st.expander("City summary table (2019–2024)"):
            st.dataframe(
                summary.rename(columns={"location": "City"}).round(2),
                hide_index=True, width="stretch",
                column_config={"wet_hour_share": st.column_config.NumberColumn(
                    "Wet hours", format="percent")},
            )


# ============================================================
# Tab 3: Model performance
# ============================================================

with tab_models:
    note("All results use a chronological split: each city's last 20% of "
         "hours (Oct 2023 – Dec 2024) is held out and never used for "
         "training or tuning.")

    if evaluation is not None:
        left, right = st.columns(2)
        with left:
            ordered = evaluation.sort_values("MAE", ascending=False)
            figure = go.Figure(go.Bar(
                x=ordered["MAE"], y=ordered["model"], orientation="h",
                marker=dict(color=[model_color(m) for m in ordered["model"]],
                            cornerradius=4),
                text=[f"{v:.3f}" for v in ordered["MAE"]],
                textposition="outside",
                hovertemplate="%{y}: MAE %{x:.4f} °C<extra></extra>",
            ))
            figure.update_layout(title="One-hour-ahead MAE (°C)",
                                 xaxis_range=[0, ordered["MAE"].max() * 1.18])
            chart(figure, height=340)
        with right:
            by_city = read_csv(PATHS["by_city"])
            if by_city is not None:
                figure = px.bar(
                    by_city, x="city", y="MAE", color="model",
                    barmode="group", color_discrete_map=COLORS,
                    category_orders={"city": CITIES},
                    labels={"city": "", "MAE": "MAE (°C)", "model": ""},
                    title="MAE by city",
                )
                figure.update_traces(marker_cornerradius=4)
                figure.update_layout(bargap=0.25, bargroupgap=0.08)
                chart(figure, height=340)

    by_month = read_csv(PATHS["by_month"])
    if by_month is not None:
        monthly_mae = (by_month.groupby(["month", "model"], as_index=False)
                       ["MAE"].mean())
        figure = px.line(
            monthly_mae, x="month", y="MAE", color="model", markers=True,
            color_discrete_map=COLORS,
            labels={"month": "", "MAE": "MAE (°C)", "model": ""},
            title="Error through the test period (mean over cities)",
        )
        figure.update_layout(hovermode="x unified")
        chart(figure, height=360)

    # ---------------- Backtest explorer ----------------
    st.subheader("🔍 Backtest explorer")
    note("Pick any week in the held-out test period to compare the actual "
         "next-hour temperature with each model's prediction.")
    test = load_test_features()
    city_test = test[test["location"] == selected_city].sort_values("time")
    first_day = city_test["time"].min().date()
    last_start = (city_test["time"].max() - pd.Timedelta(days=7)).date()
    start_day = st.slider("Week starting", min_value=first_day,
                          max_value=last_start, value=last_start,
                          format="DD MMM YYYY")
    window = city_test[
        (city_test["time"] >= pd.Timestamp(start_day))
        & (city_test["time"] < pd.Timestamp(start_day) + pd.Timedelta(days=7))
    ]
    target_times = window["time"] + pd.Timedelta(hours=1)
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=target_times, y=window[TARGET_COLUMN], name="Actual",
        line=dict(color=DARK["text"], width=3)))
    figure.add_trace(go.Scatter(
        x=target_times, y=window["temperature_2m"],
        name="Persistence baseline",
        line=dict(color=MUTED, width=1.5, dash="dot")))
    backtest_rows = [{
        "Model": "Persistence baseline",
        "MAE (°C)": float(np.abs(window["temperature_2m"]
                                 - window[TARGET_COLUMN]).mean()),
    }]
    for name in available_models:
        predicted = models[name].predict(window[FEATURE_COLUMNS])
        figure.add_trace(go.Scatter(
            x=target_times, y=predicted, name=name,
            line=dict(color=COLORS[name], width=2)))
        backtest_rows.append({
            "Model": name,
            "MAE (°C)": float(np.abs(predicted - window[TARGET_COLUMN]).mean()),
        })
    figure.update_layout(
        title=f"{selected_city}, week of {start_day:%d %b %Y}",
        hovermode="x unified", yaxis_title="°C")
    chart_col, table_col = st.columns([4, 1])
    with chart_col:
        chart(figure, height=430)
    with table_col:
        st.write("")
        st.write("")
        st.caption("This week")
        st.dataframe(
            pd.DataFrame(backtest_rows).sort_values("MAE (°C)"),
            hide_index=True, width="stretch",
            column_config={"MAE (°C)":
                           st.column_config.NumberColumn(format="%.3f")},
        )

    # ---------------- Horizons ----------------
    if horizons is not None:
        st.subheader("⏱️ Forecasting further ahead")
        note("Models retrained for each horizon and evaluated on identical "
             "test rows. Seasonal persistence uses the temperature 24 hours "
             "before the target hour (identical to persistence at t+24h).")
        left, right = st.columns([3, 2])
        with left:
            figure = px.line(
                horizons, x="horizon_hours", y="MAE", color="model",
                markers=True, log_x=True, color_discrete_map=COLORS,
                labels={"horizon_hours": "Hours ahead", "MAE": "MAE (°C)",
                        "model": ""},
                title="Error grows with the horizon",
            )
            # Both baselines are neutral grey; dash style and marker
            # shape tell them apart.
            figure.for_each_trace(
                lambda t: t.update(line_dash="dot")
                if t.name == "Persistence baseline" else None)
            figure.for_each_trace(
                lambda t: t.update(line_dash="dash", marker_symbol="square")
                if t.name.startswith("Seasonal") else None)
            figure.update_xaxes(tickvals=[1, 3, 6, 24])
            figure.update_traces(marker_size=9)
            figure.update_layout(hovermode="x unified")
            chart(figure, height=420)
        with right:
            pivot = horizons.pivot(index="model", columns="horizon_hours",
                                   values="MAE")
            pivot.columns = [f"t+{h}h" for h in pivot.columns]
            st.write("")
            st.write("")
            st.dataframe(
                pivot.style.format("{:.3f}").highlight_min(
                    axis=0, color="#1b64be"),
                width="stretch",
            )
            significance = read_csv(PATHS["significance"])
            if significance is not None:
                with st.expander("Diebold–Mariano significance tests"):
                    st.caption("Negative statistic: model A has lower "
                               "absolute error than model B.")
                    st.dataframe(significance.round(4), hide_index=True,
                                 width="stretch")

        importance = read_csv(PATHS["importance"])
        if importance is not None:
            horizon_choice = st.radio(
                "Feature importance for horizon",
                sorted(importance["horizon_hours"].unique()),
                format_func=lambda h: f"t+{h}h", horizontal=True,
            )
            subset = importance[
                importance["horizon_hours"] == horizon_choice
            ].sort_values("mae_increase_mean")
            subset = subset[subset["mae_increase_mean"] > 0]
            figure = go.Figure(go.Bar(
                x=subset["mae_increase_mean"], y=subset["feature"],
                orientation="h",
                marker=dict(color=model_color(subset["model"].iloc[0]),
                            cornerradius=4),
                customdata=subset["mae_increase_std"],
                hovertemplate="%{y}: +%{x:.3f} ± %{customdata:.3f} °C"
                              "<extra></extra>",
            ))
            figure.update_xaxes(type="log", title="MAE increase when the "
                                "feature is shuffled (°C, log scale)")
            figure.update_layout(
                title=f"Which inputs matter: {subset['model'].iloc[0]}, "
                      f"t+{horizon_choice}h")
            chart(figure, height=480)

    # ---------------- Tuning ----------------
    tuning = read_csv(PATHS["tuning"])
    if tuning is not None:
        st.subheader("🎛️ Hyperparameter tuning")
        best_params = read_json(BEST_PARAMS_PATH) or {}
        note(best_params.get("method", ""))
        figure = px.strip(
            tuning, x="mean_mae", y="model", color="model",
            color_discrete_map=COLORS, hover_data=["params", "std_mae"],
            labels={"mean_mae": "Cross-validated MAE (°C)", "model": ""},
            title="Every candidate setting (lower is better)",
        )
        figure.update_traces(marker=dict(size=12, line=dict(
            color=DARK["surface"], width=1.5)))
        figure.update_layout(showlegend=False)
        chart(figure, height=280)
        with st.expander("Chosen settings"):
            st.json(best_params.get("params", {}))


# ============================================================
# Tab 4: Live accuracy
# ============================================================

with tab_accuracy:
    note("Forecasts are logged every hour (scheduled job or the Log button) "
         "and later matched with what actually happened. Met Éireann "
         "readings are independent station measurements in whole degrees; "
         "Open-Meteo archive values are reanalysis estimates from the same "
         "source family as the training data.")

    full_log = pd.read_csv(LOG_PATH) if LOG_PATH.exists() else pd.DataFrame()
    version = current_model_version()
    log = (full_log[full_log["model_version"] == version]
           if "model_version" in full_log else full_log)
    older = len(full_log) - len(log)
    if older:
        note(f"Scores below use the current trained models (version "
             f"<code>{version}</code>). {older} forecasts from earlier "
             "model versions are kept in the log but not scored.")
    if live_eval is None or live_eval.empty:
        waiting = len(log)
        cities = log["city"].nunique() if not log.empty else 0
        st.info(
            f"⏳ Collecting: {waiting} forecasts from the current models "
            f"({cities} cities) are waiting for observations. Met Éireann "
            "readings are matched within the hour; Open-Meteo archive "
            "values after a few days. Scores appear here automatically "
            "while `python -m src.evaluation.live_cycle` runs hourly."
        )
    else:
        cards = st.columns(4)
        station = live_eval[live_eval["reference"] == "Met Éireann station"]
        archive = live_eval[live_eval["reference"] == "Open-Meteo archive"]
        kpi(cards[0], "Forecasts logged", f"{len(log):,}",
            f"{log['city'].nunique() if not log.empty else 0} cities")
        if not station.empty:
            best_station = station.sort_values("MAE_C").iloc[0]
            kpi(cards[1], "Matched with Met Éireann",
                f"{int(station['matched_forecasts'].max()):,}", "per model")
            kpi(cards[2], "Best vs stations",
                f"{best_station['MAE_C']:.2f} °C",
                f"MAE · {best_station['model']}")
        if not archive.empty:
            best_archive = archive.sort_values("MAE_C").iloc[0]
            kpi(cards[3], "Best vs archive",
                f"{best_archive['MAE_C']:.2f} °C",
                f"MAE · {best_archive['model']}")

        figure = px.bar(
            live_eval, x="model", y="MAE_C", color="model",
            facet_col="reference", color_discrete_map=COLORS,
            text_auto=".2f",
            category_orders={"model": [*MODELS, "Persistence baseline"]},
            labels={"MAE_C": "MAE (°C)", "model": ""},
            title="Live MAE by reference",
        )
        figure.update_traces(marker_cornerradius=4)
        figure.update_layout(showlegend=False)
        figure.for_each_annotation(
            lambda a: a.update(text=a.text.split("=")[-1]))
        chart(figure, height=380)

        if "met_eireann_temperature_c" in log:
            matched = log.dropna(subset=["met_eireann_temperature_c"])
        else:
            matched = pd.DataFrame()
        if not matched.empty:
            left, right = st.columns(2)
            with left:
                figure = px.scatter(
                    matched, x="met_eireann_temperature_c",
                    y="predicted_temperature_c", color="model",
                    color_discrete_map=COLORS, opacity=0.8,
                    hover_data=["city", "target_time_local"],
                    labels={"met_eireann_temperature_c": "Observed (°C)",
                            "predicted_temperature_c": "Predicted (°C)",
                            "model": ""},
                    title="Predicted vs Met Éireann observed",
                )
                values = matched[["met_eireann_temperature_c",
                                  "predicted_temperature_c"]]
                low, high = values.min().min() - 1, values.max().max() + 1
                figure.add_shape(type="line", x0=low, y0=low, x1=high,
                                 y1=high, line=dict(color=MUTED, dash="dash"))
                chart(figure, height=420)
            with right:
                matched = matched.assign(
                    error=matched["predicted_temperature_c"]
                    - matched["met_eireann_temperature_c"],
                    target=pd.to_datetime(matched["target_time_local"]),
                )
                figure = px.scatter(
                    matched.sort_values("target"), x="target", y="error",
                    color="model", color_discrete_map=COLORS,
                    hover_data=["city"],
                    labels={"target": "", "error": "Forecast − observed (°C)",
                            "model": ""},
                    title="Errors over time",
                )
                figure.add_hline(y=0, line_color=MUTED, line_dash="dash")
                chart(figure, height=420)

    if not full_log.empty:
        with st.expander(f"Full forecast log ({len(full_log):,} records)"):
            st.dataframe(full_log.tail(300).iloc[::-1], hide_index=True,
                         width="stretch")


# ============================================================
# Tab 5: Big data
# ============================================================

with tab_bigdata:
    if scalability is None:
        st.info("Run `python -m src.evaluation.scalability_experiment_v3`.")
    else:
        note("Pandas and Apache Spark (local mode, all cores) read the same "
             "Parquet files. Larger sizes repeat the historical rows as "
             "separate virtual stations; outputs of both engines were "
             "cross-checked at every size.")
        ok = scalability[scalability["status"] == "ok"]
        workload = st.radio("Workload", sorted(ok["workload"].unique()),
                            horizontal=True)
        rows = ok[(ok["workload"] == workload) & (ok["mode"] == "end-to-end")]

        left, right = st.columns(2)
        with left:
            figure = px.line(
                rows, x="records", y="median_seconds", color="engine",
                markers=True, log_x=True, log_y=True,
                color_discrete_map=COLORS,
                labels={"records": "Records", "median_seconds": "Seconds",
                        "engine": ""},
                title="End-to-end run time (median of 3)",
            )
            figure.update_traces(marker_size=9, line_width=2.5)
            figure.update_layout(hovermode="x unified")
            figure.update_xaxes(**RECORD_TICKS)
            figure.update_yaxes(**SECOND_TICKS)
            chart(figure, height=400)
        with right:
            pivot = rows.pivot(index="records", columns="engine",
                               values="median_seconds").reset_index()
            pivot["speedup"] = pivot["Pandas"] / pivot["PySpark"]
            figure = go.Figure(go.Scatter(
                x=pivot["records"], y=pivot["speedup"], mode="lines+markers",
                line=dict(color=COLORS["PySpark"], width=2.5),
                marker=dict(size=9),
                hovertemplate="%{x:,} rows: %{y:.2f}×<extra></extra>",
                name="Spark speed-up",
            ))
            figure.add_hline(y=1, line_dash="dash", line_color=MUTED,
                             annotation_text="equal speed",
                             annotation_font_color=MUTED)
            figure.update_xaxes(type="log", title="Records", **RECORD_TICKS)
            figure.update_yaxes(title="Pandas time ÷ Spark time")
            figure.update_layout(title="Where Spark overtakes Pandas")
            chart(figure, height=400)

        figure = px.line(
            rows, x="records", y="peak_memory_mb", color="engine",
            markers=True, log_x=True, color_discrete_map=COLORS,
            labels={"records": "Records", "peak_memory_mb": "Peak memory (MB)",
                    "engine": ""},
            title="Peak memory",
        )
        figure.update_traces(marker_size=9, line_width=2.5)
        figure.update_layout(hovermode="x unified")
        figure.update_xaxes(**RECORD_TICKS)
        chart(figure, height=360)

        with st.expander("All measurements"):
            st.dataframe(scalability, hide_index=True, width="stretch")
        meta = read_json(PATHS["scalability_meta"])
        if meta:
            with st.expander("Experiment set-up and limitations"):
                st.write(f"**Spark** {meta['spark_version']} "
                         f"({meta['spark_master']}, driver memory "
                         f"{meta['spark_driver_memory']}) · **Python** "
                         f"{meta['python_version']} · **CPU cores** "
                         f"{meta['cpu_count']} · {meta['platform']}")
                for name, text in meta["workloads"].items():
                    st.write(f"**{name.capitalize()}:** {text}")
                st.write(meta["memory_method"])
                for limitation in meta["limitations"]:
                    st.write(f"- {limitation}")


# ============================================================
# Tab 6: About
# ============================================================

with tab_about:
    st.markdown(
        f"""
### About this platform

**Research question.** How accurately can machine learning forecast
short-term temperature in Irish cities, and when does a Big Data engine
(Apache Spark) become worthwhile for processing the data?

**Pipeline.** Open-Meteo archive → validation (continuity, duplicates) →
Parquet / SQLite → leakage-aware features → chronological split →
Linear Regression, Random Forest, Gradient Boosting (tuned with
rolling-origin cross-validation) → evaluation by city, month and horizon
→ live forecasts checked against Met Éireann stations.

**Features ({len(FEATURE_COLUMNS)}).** Current weather; temperature 1, 3,
24 and 168 hours earlier; mean of the previous 24 hours; lagged humidity,
precipitation and wind; hour of day and day of year (sine/cosine).

**Data sources.**
- Open-Meteo Historical Weather and Forecast APIs (CC BY 4.0).
- Met Éireann hourly station observations (CC BY 4.0). Stations used:
  {"; ".join(f"{c}: {s}" for c, s in STATION_LABELS.items())}.

**Limitations.**
- Open-Meteo values are reanalysis/model estimates, not station readings.
- Met Éireann publishes whole degrees, and the Galway and Limerick
  stations are about 20 km from the cities.
- Spark ran in local mode on one machine; larger benchmark sizes repeat
  historical rows.
"""
    )
    st.caption("MSc research project — Weather Forecasting Platform")
