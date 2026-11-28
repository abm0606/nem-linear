"""Hourly temperature from Open-Meteo (free, no key), from one of two sources:

- "archive":  observed weather (reanalysis), https://open-meteo.com/en/docs/historical-weather-api
- "forecast": the forecast made 24 h before each hour (Previous Runs API, NCEP GFS, from March 2021),
              https://open-meteo.com/en/docs/previous-runs-api . This is what a day-ahead forecaster
              would actually have, so it respects the information set.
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
    variable: str = "temperature_2m",
    model: str | None = None,
) -> dict:
    """Call the API and return the raw JSON payload as a dict. Network only, no parsing.

    Retries server errors (5xx, e.g. "service is overloaded") with exponential backoff.
    """
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": variable,                    # e.g. "temperature_2m_previous_day1" for the forecast
        "timezone": timezone,
    }
    if model is not None:
        params["models"] = model               # e.g. "gfs_seamless"
    for attempt in range(retries):
        response = requests.get(archive_url, params=params, timeout=timeout)
        if response.status_code < 500:        # success or client error: don't retry
            break
        time.sleep(5 * 2**attempt)            # 5 s, 10 s, 20 s
    response.raise_for_status()
    return response.json()


def parse_open_meteo(payload: dict) -> pd.DataFrame:
    """JSON payload -> DataFrame with columns ["time", "temperature"].

    Works for any single hourly variable ("temperature_2m" or "temperature_2m_previous_day1").
    """
    df = pd.DataFrame(payload["hourly"])
    value_cols = [c for c in df.columns if c != "time"]
    if len(value_cols) != 1:
        raise ValueError(f"expected one hourly variable, got {value_cols}")
    df = df.rename(columns={value_cols[0]: "temperature"})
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


def long_gap_flags(hourly: pd.DataFrame, half_hourly: pd.DataFrame, max_gap_hours: int = 3) -> pd.Series:
    """True for half-hourly rows that lie inside a run of more than `max_gap_hours` missing hourly values.

    Short gaps are fine to interpolate; long ones (the GFS archive has a 492-hour hole in
    Dec 2023 - Jan 2024) would become a straight line, so the caller should fill them instead.
    """
    miss = hourly.set_index("time")["temperature"].isna()
    run_id = (miss != miss.shift()).cumsum()
    flags = pd.Series(False, index=half_hourly.index)
    for _, run in miss.groupby(run_id):
        if run.iloc[0] and len(run) > max_gap_hours:
            lo = run.index.min() - pd.Timedelta(hours=1)      # interpolated values reach back to here
            hi = run.index.max() + pd.Timedelta(hours=1)
            flags |= half_hourly["time"].between(lo, hi, inclusive="neither")
    return flags


def fetch_all_regions(
    cities: dict,
    archive_url: str,
    start_date: str,
    end_date: str,
    timezone: str,
    sleep_seconds: float = 1.0,
    variable: str = "temperature_2m",
    model: str | None = None,
) -> pd.DataFrame:
    """For each region's city: fetch -> parse -> to_half_hourly, then stack.

    Output columns: ["region", "time", "temperature", "long_gap"]
    long_gap = True where the value was interpolated across a gap longer than 3 hours.

    `cities` comes from config: {"NSW1": {"name": "Sydney", "lat": ..., "lon": ...}, ...}
    """
    pieces = []
    for region, city in cities.items():
        payload = fetch_hourly_temperature_json(
            archive_url, city["lat"], city["lon"], start_date, end_date, timezone,
            variable=variable, model=model,
        )
        hourly = parse_open_meteo(payload)
        n_missing = int(hourly["temperature"].isna().sum())     # forecast archives can have gaps
        hh = to_half_hourly(hourly)
        hh["long_gap"] = long_gap_flags(hourly, hh)
        hh.insert(0, "region", region)
        pieces.append(hh)
        print(f"{region} ({city['name']}): {len(hh):,} rows, {n_missing} missing hourly values")
        time.sleep(sleep_seconds)

    return pd.concat(pieces, ignore_index=True)


if __name__ == "__main__":
    # Offline check with a fake payload shaped like the real response
    payload = {"hourly": {"time": ["2022-01-01T00:00", "2022-01-01T01:00", "2022-01-01T02:00"],
                          "temperature_2m": [20.0, 21.0, 19.0]}}
    hourly = parse_open_meteo(payload)
    print(hourly, hourly.dtypes, sep="\n")
    print(to_half_hourly(hourly))   # 20.0, 20.5, 21.0, 20.0, 19.0