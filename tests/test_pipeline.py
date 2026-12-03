import numpy as np
import pandas as pd
import pytest

from src.features.build_features import build_features
from src.models.multi_horizon import diebold_mariano
from src.models.train_models import TEST_FRACTION, chronological_split


def make_weather(cities=("Cork", "Dublin"), hours=200, start="2024-01-01"):
    frames = []
    for offset, city in enumerate(cities):
        times = pd.date_range(start, periods=hours, freq="h")
        frames.append(pd.DataFrame({
            "time": times,
            "location": city,
            # Distinct, easily checked values: temperature = hour index.
            "temperature_2m": np.arange(hours, dtype=float) + 1000 * offset,
            "relative_humidity_2m": 80.0,
            "precipitation": 0.1,
            "wind_speed_10m": 5.0,
        }))
    return pd.concat(frames, ignore_index=True)


# ---------------- build_features ----------------

def test_lags_and_target_use_correct_hours():
    df, _, target, _ = build_features(make_weather())
    row = df[df["location"] == "Cork"].iloc[0]
    t = row["temperature_2m"]

    assert row["temperature_lag_1"] == t - 1
    assert row["temperature_lag_24"] == t - 24
    assert row["temperature_lag_168"] == t - 168
    assert row[target] == t + 1


def test_rolling_mean_excludes_current_hour():
    df, _, _, _ = build_features(make_weather())
    row = df.iloc[0]
    t = row["temperature_2m"]
    # Mean of hours t-24 .. t-1.
    assert row["temperature_rolling_mean_24"] == pytest.approx(t - 12.5)


def test_features_do_not_cross_cities():
    df, _, target, _ = build_features(make_weather())
    dublin = df[df["location"] == "Dublin"]
    # Dublin values are >= 1000; a Cork value leaking in would be < 1000.
    assert (dublin["temperature_lag_168"] >= 1000).all()
    assert (dublin[target] >= 1000).all()


def test_rows_without_history_or_target_are_removed():
    hours = 200
    df, _, _, removed = build_features(make_weather(hours=hours))
    per_city = hours - 168 - 1  # 168 hours of history, 1 missing target
    assert len(df) == 2 * per_city
    assert removed == 2 * (168 + 1)
    assert not df.isna().any().any()


def test_non_hourly_gap_is_rejected():
    weather = make_weather().drop(index=50)
    with pytest.raises(ValueError, match="Non-hourly"):
        build_features(weather)


def test_duplicate_timestamps_are_rejected():
    weather = make_weather()
    weather = pd.concat([weather, weather.iloc[[10]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        build_features(weather)


# ---------------- chronological_split ----------------

def test_split_is_chronological_per_city():
    weather = make_weather(hours=100)
    train, test = chronological_split(weather)

    for city in weather["location"].unique():
        city_train = train[train["location"] == city]
        city_test = test[test["location"] == city]
        assert city_train["time"].max() < city_test["time"].min()
        assert len(city_test) == 100 - int(100 * (1 - TEST_FRACTION))

    assert len(train) + len(test) == len(weather)


# ---------------- Diebold-Mariano ----------------

def test_diebold_mariano_detects_clearly_better_model():
    rng = np.random.default_rng(0)
    n = 2000
    groups = pd.Series(["A"] * (n // 2) + ["B"] * (n // 2))
    small = rng.normal(0, 0.5, n)
    large = rng.normal(0, 1.0, n)

    statistic, p_value = diebold_mariano(small, large, 1, groups)
    assert statistic < 0
    assert p_value < 0.001


def test_diebold_mariano_identical_errors_is_undefined():
    errors = np.ones(100)
    groups = pd.Series(["A"] * 100)
    statistic, p_value = diebold_mariano(errors, errors, 1, groups)
    assert np.isnan(statistic) and np.isnan(p_value)
