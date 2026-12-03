"""
Hourly station observations from Met Éireann (Ireland's national
meteorological service), used as an independent reference for live
forecasts.

Data: Met Éireann, licensed under CC BY 4.0
(https://www.met.ie/about-us/specialist-services/open-data).

Notes and limitations:
- The observations service only covers today and yesterday, so live
  forecasts must be checked at least once a day.
- Temperatures are published as whole degrees Celsius, so a perfect
  forecast still shows up to 0.5 °C rounding error.
- Galway and Limerick have no synoptic station in the city; the
  nearest stations (Athenry, Shannon Airport) are about 20 km away.
- An unknown station slug silently returns Dublin Airport data, so the
  station name in every response is checked.
"""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests

BASE_URL = "https://prodapi.metweb.ie/observations/{station}/{day}"
TIMEZONE = "Europe/Dublin"
USER_AGENT = "weather-forecasting-research-platform"

# City -> (API slug, station name the API must return)
STATIONS = {
    "Dublin": ("dublin", "Dublin Airport"),
    "Cork": ("cork", "Cork"),
    "Galway": ("athenry", "Athenry"),
    "Limerick": ("shannon", "Shannon"),
}

STATION_LABELS = {
    "Dublin": "Dublin Airport",
    "Cork": "Cork Airport",
    "Galway": "Athenry (~20 km from Galway)",
    "Limerick": "Shannon Airport (~20 km from Limerick)",
}


def fetch_observations(city, day):
    """
    Return hourly observations for 'today' or 'yesterday' as a
    DataFrame with columns time (Irish local, naive) and
    temperature_c. Raises ValueError if the API answers for a
    different station than the one requested.
    """

    if city not in STATIONS:
        raise ValueError(f"No Met Éireann station configured for {city}")
    if day not in ("today", "yesterday"):
        raise ValueError("day must be 'today' or 'yesterday'")

    slug, expected_name = STATIONS[city]
    response = requests.get(
        BASE_URL.format(station=slug, day=day),
        headers={"User-Agent": USER_AGENT},
        timeout=30,
    )
    response.raise_for_status()
    records = response.json()

    if not records:
        return pd.DataFrame(columns=["time", "temperature_c"])

    names = {str(record.get("name", "")).strip() for record in records}
    if names != {expected_name}:
        raise ValueError(
            f"Met Éireann returned station {sorted(names)} for {city}; "
            f"expected {expected_name}."
        )

    rows = []
    for record in records:
        temperature = str(record.get("temperature", "")).strip()
        try:
            value = float(temperature)
        except ValueError:
            continue  # missing reading, e.g. "-"
        rows.append({
            "time": pd.to_datetime(
                f"{record['date']} {record['reportTime']}",
                format="%d-%m-%Y %H:%M",
            ),
            "temperature_c": value,
        })

    return (
        pd.DataFrame(rows, columns=["time", "temperature_c"])
        .drop_duplicates("time")
        .sort_values("time")
        .reset_index(drop=True)
    )


def day_label(target_time, now=None):
    """'today', 'yesterday', or None if outside the service window."""

    now = now or datetime.now(ZoneInfo(TIMEZONE)).replace(tzinfo=None)
    target_date = pd.Timestamp(target_time).date()
    if target_date == now.date():
        return "today"
    if target_date == (now - timedelta(days=1)).date():
        return "yesterday"
    return None
