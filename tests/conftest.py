"""Shared test fixtures: small SYNTHETIC datasets, so tests run in seconds without internet.

Tests never touch data/ or the real APIs (except the ones marked @pytest.mark.network).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nemprice.config import load_config


@pytest.fixture
def cfg():
    return load_config()


def make_half_hourly(days: int = 10, regions=("NSW1", "SA1"), start: str = "2022-01-01",
                     seed: int = 0) -> pd.DataFrame:
    """Clean 30-min table like the output of clean.py, with a daily price shape plus noise.

    Columns: region, settlement_time, date, interval, rrp, demand, suspension, fy
    """
    rng = np.random.default_rng(seed)
    first_end = pd.Timestamp(start) + pd.Timedelta(minutes=30)
    times = pd.date_range(first_end, periods=days * 48, freq="30min")
    interval = np.tile(np.arange(1, 49), days)
    date = np.repeat(pd.date_range(start, periods=days, freq="D").to_numpy(), 48)
    frames = []
    for r in regions:
        shape = np.sin(2 * np.pi * (interval - 1) / 48)
        frames.append(pd.DataFrame({
            "region": r,
            "settlement_time": times,
            "date": date,
            "interval": interval,
            "rrp": 80 + 40 * shape + rng.normal(0, 10, len(times)),
            "demand": 7000 + 1500 * shape + rng.normal(0, 100, len(times)),
            "suspension": 0,
            "fy": 2022,
        }))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def half_hourly():
    return make_half_hourly()


@pytest.fixture
def raw_5min():
    """Raw AEMO-style rows: one region, one hour of 5-minute data, as strings like the CSV."""
    times = pd.date_range("2022-01-01 00:05", "2022-01-01 01:00", freq="5min")
    return pd.DataFrame({
        "REGION": "NSW1",
        "SETTLEMENTDATE": times.strftime("%Y/%m/%d %H:%M:%S"),
        "TOTALDEMAND": np.arange(1, 13) * 100.0,
        "RRP": np.arange(1, 13, dtype=float),
        "PERIODTYPE": "TRADE",
    })


@pytest.fixture
def regression_data():
    """y = 2 + 3*x1 - 1*x2 + noise, n = 2000."""
    rng = np.random.default_rng(1)
    n = 2000
    X = rng.normal(size=(n, 2))
    y = 2 + 3 * X[:, 0] - 1 * X[:, 1] + rng.normal(0, 0.5, n)
    return X, y
