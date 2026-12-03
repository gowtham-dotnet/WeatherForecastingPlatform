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


# ---------------- calendar features ----------------

def test_calendar_features_are_cyclic():
    df, _, _, _ = build_features(make_weather(hours=200))
    midnight = df[df["time"].dt.hour == 0].iloc[0]
    six_am = df[df["time"].dt.hour == 6].iloc[0]
    assert midnight["hour_sin"] == pytest.approx(0.0)
    assert midnight["hour_cos"] == pytest.approx(1.0)
    assert six_am["hour_sin"] == pytest.approx(1.0)
    assert (df[["hour_sin", "hour_cos", "doy_sin", "doy_cos"]].abs() <= 1).all().all()


# ---------------- live features match training ----------------

def test_live_features_match_training_features(monkeypatch):
    import datetime as dt
    from src.data import live_weather
    from src.features.build_features import FEATURE_COLUMNS

    weather = make_weather(cities=("Cork",), hours=200)
    weather["temperature_2m"] = np.sin(np.arange(200) / 7) * 5 + 10

    training, _, _, _ = build_features(weather)
    last_input_time = training["time"].max()

    class FixedNow(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return last_input_time.to_pydatetime().replace(tzinfo=tz)

    monkeypatch.setattr(live_weather, "datetime", FixedNow)
    live = live_weather.build_latest_features(
        weather[weather["time"] <= last_input_time]
    )

    expected = training[training["time"] == last_input_time][FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(
        live.reset_index(drop=True), expected.reset_index(drop=True),
        check_exact=False, rtol=1e-12,
    )


# ---------------- Met Éireann client ----------------

class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def met_record(name, temperature, time="05:00"):
    return {"name": name, "temperature": temperature,
            "date": "03-12-2026", "reportTime": time}


def test_met_eireann_rejects_wrong_station(monkeypatch):
    from src.data import met_eireann

    monkeypatch.setattr(
        met_eireann.requests, "get",
        lambda *a, **k: FakeResponse([met_record("Dublin Airport", "5")]),
    )
    with pytest.raises(ValueError, match="expected Cork"):
        met_eireann.fetch_observations("Cork", "today")


def test_met_eireann_parses_and_skips_missing(monkeypatch):
    from src.data import met_eireann

    payload = [met_record("Cork", "7", "05:00"), met_record("Cork", "-", "04:00"),
               met_record("Cork", "-2", "03:00")]
    monkeypatch.setattr(met_eireann.requests, "get",
                        lambda *a, **k: FakeResponse(payload))
    observed = met_eireann.fetch_observations("Cork", "today")
    assert observed["temperature_c"].tolist() == [-2.0, 7.0]
    assert observed["time"].iloc[-1] == pd.Timestamp("2026-12-03 05:00")


# ---------------- live accuracy summary ----------------

def test_live_summary_includes_persistence_once_per_hour():
    from src.evaluation.verify_live_forecasts import PERSISTENCE, summarise

    log = pd.DataFrame({
        "city": ["Cork", "Cork"],
        "model": ["Random Forest", "Linear Regression"],
        "target_time_local": ["2026-12-03T05:00:00"] * 2,
        "predicted_temperature_c": [6.0, 8.0],
        "input_temperature_c": [5.0, 5.0],
        "met_eireann_temperature_c": [7.0, 7.0],
        "reference_temperature_c": [np.nan, np.nan],
    })
    summary = summarise(log).set_index("model")
    assert summary.loc["Random Forest", "MAE_C"] == 1.0
    assert summary.loc["Linear Regression", "bias_C"] == 1.0
    assert summary.loc[PERSISTENCE, "matched_forecasts"] == 1
    assert summary.loc[PERSISTENCE, "MAE_C"] == 2.0
    assert set(summary["reference"]) == {"Met Éireann station"}


# ---------------- scalability portability ----------------

def test_scalability_v3_imports_without_resource_module(monkeypatch):
    import importlib
    import sys

    monkeypatch.setitem(sys.modules, "resource", None)  # as on Windows
    module = importlib.import_module("src.evaluation.scalability_experiment_v3")
    importlib.reload(module)


def test_peak_memory_uses_working_set_on_windows(monkeypatch):
    import sys
    import types
    from src.evaluation import scalability_experiment_v3 as v3

    fake_psutil = types.SimpleNamespace(Process=lambda: types.SimpleNamespace(
        memory_info=lambda: types.SimpleNamespace(peak_wset=512 * 1024 * 1024)))
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setitem(sys.modules, "resource", None)
    assert v3.peak_rss_mb_self() == 512


def test_windows_without_winutils_fails_early(monkeypatch):
    import sys
    from src.evaluation import scalability_experiment_v3 as v3

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("HADOOP_HOME", raising=False)
    with pytest.raises(RuntimeError, match="winutils"):
        v3.check_windows_hadoop()


# ---------------- data snapshot ----------------

def test_snapshot_checksum_matches_manifest():
    from src.data.snapshot import manifest, verify_snapshot

    assert verify_snapshot() == manifest()["sha256"]
