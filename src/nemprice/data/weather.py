"""Historical hourly temperature from the Open-Meteo archive API (free, no key).

API docs: https://open-meteo.com/en/docs/historical-weather-api
"""

from __future__ import annotations

import time

import pandas as pd
import requests


def fetch_hourly_temperature_json(
    archive_url: str,
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    timezone: str,
    timeout: float = 60,
    retries: int = 3,
) -> dict:
    """Call the API and return the raw JSON payload as a dict. Network only, no parsing.

    Retries server errors (5xx, e.g. "service is overloaded") with exponential backoff.
    """
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m",
        "timezone": timezone,
    }
    for attempt in range(retries):
        response = requests.get(archive_url, params=params, timeout=timeout)
        if response.status_code < 500:        # success or client error: don't retry
            break
        time.sleep(5 * 2**attempt)            # 5 s, 10 s, 20 s
    response.raise_for_status()
    return response.json()


def parse_open_meteo(payload: dict) -> pd.DataFrame:
    """JSON payload -> DataFrame with columns ["time", "temperature"]."""
    df = pd.DataFrame(payload["hourly"])
    df = df.rename(columns={"temperature_2m": "temperature"})
    df["time"] = pd.to_datetime(df["time"], format="%Y-%m-%dT%H:%M")
    return df[["time", "temperature"]]


def to_half_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Upsample hourly temperature to 30 minutes with linear interpolation."""
    return (
        df.assign(time=pd.to_datetime(df["time"]))
        .set_index("time")
        .sort_index()
        .resample("30min")
        .asfreq()
        .interpolate(method="time")
        .reset_index()
    )


def fetch_all_regions(
    cities: dict,
    archive_url: str,
    start_date: str,
    end_date: str,
    timezone: str,
    sleep_seconds: float = 1.0,
) -> pd.DataFrame:
    """For each region's city: fetch -> parse -> to_half_hourly, then stack.

    Output columns: ["region", "time", "temperature"]

    `cities` comes from config: {"NSW1": {"name": "Sydney", "lat": ..., "lon": ...}, ...}
    """
    pieces = []
    for region, city in cities.items():
        payload = fetch_hourly_temperature_json(
            archive_url, city["lat"], city["lon"], start_date, end_date, timezone
        )
        hh = to_half_hourly(parse_open_meteo(payload))
        hh.insert(0, "region", region)
        pieces.append(hh)
        print(f"{region} ({city['name']}): {len(hh):,} rows")
        time.sleep(sleep_seconds)

    return pd.concat(pieces, ignore_index=True)


if __name__ == "__main__":
    # Offline check with a fake payload shaped like the real response
    payload = {"hourly": {"time": ["2022-01-01T00:00", "2022-01-01T01:00", "2022-01-01T02:00"],
                          "temperature_2m": [20.0, 21.0, 19.0]}}
    hourly = parse_open_meteo(payload)
    print(hourly, hourly.dtypes, sep="\n")
    print(to_half_hourly(hourly))   # 20.0, 20.5, 21.0, 20.0, 19.0