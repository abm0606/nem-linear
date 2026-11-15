import numpy as np
import pandas as pd
import pytest

from nemprice.data import weather

PAYLOAD = {
    "latitude": -33.875,
    "longitude": 151.25,
    "timezone": "Australia/Brisbane",
    "hourly_units": {"time": "iso8601", "temperature_2m": "°C"},
    "hourly": {
        "time": ["2022-01-01T00:00", "2022-01-01T01:00", "2022-01-01T02:00"],
        "temperature_2m": [20.0, 21.0, 19.0],
    },
}


def test_parse_open_meteo():
    df = weather.parse_open_meteo(PAYLOAD)
    assert list(df.columns) == ["time", "temperature"]
    assert len(df) == 3
    assert pd.api.types.is_datetime64_any_dtype(df["time"])
    assert df["time"].iloc[0] == pd.Timestamp("2022-01-01 00:00")
    assert df["temperature"].tolist() == [20.0, 21.0, 19.0]


def test_to_half_hourly_interpolates():
    hourly = weather.parse_open_meteo(PAYLOAD)
    hh = weather.to_half_hourly(hourly)
    assert len(hh) == 5  # 00:00, 00:30, 01:00, 01:30, 02:00
    assert hh["time"].diff().dropna().eq(pd.Timedelta("30min")).all()
    np.testing.assert_allclose(hh["temperature"].to_numpy(), [20.0, 20.5, 21.0, 20.0, 19.0])


@pytest.mark.network
def test_real_api_two_days_sydney():
    """Runs only with: pytest -m network   (checks the real API still answers as expected)."""
    payload = weather.fetch_hourly_temperature_json(
        "https://archive-api.open-meteo.com/v1/archive",
        lat=-33.87, lon=151.21, start_date="2022-01-01", end_date="2022-01-02",
        timezone="Australia/Brisbane")
    df = weather.parse_open_meteo(payload)
    assert len(df) == 48
    assert df["temperature"].between(5, 45).all()
