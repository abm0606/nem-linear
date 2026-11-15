"""Build the feature table.

One row = one region x one target half-hour (settlement_time, date, interval).
Every feature must be KNOWN AT THE END OF DAY D when forecasting day D+1 (brief, Section 4):
    - lags of at least 1 day are always available (interval h of D+1 minus 24h = interval h of D)
    - demand enters only as a lag, never as the realised value of the target interval
    - temperature of the target interval is a stand-in for a weather forecast (see config)

Feature naming convention (tests rely on it):
    f"{col}_lag{d}d"     e.g. y_lag1d, y_lag7d, demand_lag1d
    f"{col}_prev_i{h:02d}"   e.g. y_prev_i01 ... y_prev_i48   (all 48 values of the previous day)
"""

from __future__ import annotations

import pandas as pd


def add_targets(df: pd.DataFrame, spike_threshold: float, asinh_scale: float = 1.0) -> pd.DataFrame:
    """Add y = asinh(rrp / scale) and spike = 1 if rrp > spike_threshold else 0.

    The spike flag is defined on the ORIGINAL price scale (300 AUD/MWh), not on y.
    Hint: reuse nemprice.features.transforms.asinh_transform
    """
    raise NotImplementedError


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar columns derived from `date`:
        dow         0=Monday ... 6=Sunday
        is_weekend  0/1
        month       1..12

    Hints:
        - df["date"].dt.dayofweek, .dt.month
        - for regression you will later one-hot encode dow (pd.get_dummies, drop_first=True).
          Why drop_first? (Think: intercept + 7 dummies = perfect collinearity.)
        - optional extension: public holidays with the `holidays` package (per state)
    """
    raise NotImplementedError


def add_daily_lags(df: pd.DataFrame, col: str, lag_days: list[int]) -> pd.DataFrame:
    """For each d in lag_days add f"{col}_lag{d}d" = value of `col` exactly d*24h earlier, same region.

    Must align by TIMESTAMP, not by row position: if a row is missing, the lag of the row
    24h later must be NaN, not the value from a different time. (There is a test for this.)

    Hints:
        - the naive df.groupby("region")[col].shift(48 * d) is WRONG when rows are missing. Why?
        - time-based way: make a copy with columns [region, settlement_time, col],
          add pd.Timedelta(days=d) to settlement_time, rename col -> new name,
          then left-merge back on [region, settlement_time]
    """
    raise NotImplementedError


def add_previous_day_profile(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """For LEAR: add all 48 values of `col` on the previous day as columns f"{col}_prev_i01".. i48.

    For a row with target date D+1, column y_prev_i05 holds y at (date D, interval 5),
    whatever the row's own interval is.

    Hints:
        - wide = df.pivot_table(index=["region", "date"], columns="interval", values=col)
        - rename the 48 columns, shift the date index forward by one day, then merge on [region, date]
    """
    raise NotImplementedError


def merge_weather(df: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Left-merge temperature onto df by region and time.

    weather columns: region, time, temperature   (time = timestamp in AEST)
    Match weather.time to df.settlement_time. Check how many rows end up without temperature.
    """
    raise NotImplementedError


def build_feature_table(prices: pd.DataFrame, weather: pd.DataFrame | None, cfg: dict) -> pd.DataFrame:
    """Full pipeline: targets -> calendar -> lags -> previous-day profile -> weather.

    `prices` is the clean 30-min table (region, settlement_time, date, interval, rrp, demand,
    suspension, fy). Read lag lists, threshold and scale from cfg["features"] / cfg["targets"].
    Apply cfg["data"]["regime"]["handling"]: "exclude" drops suspension rows, "dummy" keeps them.
    Do NOT drop rows with NaN lags here; the model step decides (first week of data has NaN lags).
    """
    raise NotImplementedError


def arx_feature_columns(cfg: dict) -> list[str]:
    """Names of the ARX features, built from the config lists. Provided as a pattern to follow."""
    cols = [f"y_lag{d}d" for d in cfg["features"]["price_lag_days"]]
    cols += [f"demand_lag{d}d" for d in cfg["features"]["demand_lag_days"]]
    if cfg["features"].get("use_temperature", False):
        cols.append("temperature")
    cols += ["is_weekend"]
    if cfg["data"]["regime"]["handling"] == "dummy":
        cols.append("suspension")
    return cols
