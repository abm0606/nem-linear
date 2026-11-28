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
import numpy as np
import holidays
from nemprice.features.transforms import asinh_transform
from nemprice.config import load_config, get_path
def add_targets(df: pd.DataFrame, spike_threshold: float, asinh_scale: float = 1.0) -> pd.DataFrame:
    """Add y = asinh(rrp / scale) and spike = 1 if rrp > spike_threshold else 0.

    The spike flag is defined on the ORIGINAL price scale (300 AUD/MWh), not on y.
    Hint: reuse nemprice.features.transforms.asinh_transform
    """
    df = df.copy()
    df["y"] = asinh_transform(df["rrp"], asinh_scale)
    df["spike"] = np.where(df["rrp"] > spike_threshold, 1, 0)
    return df

    raise NotImplementedError

def holiday_table(subdivisions: dict[str, str], years, country: str = "AU") -> pd.DataFrame:
    rows = []
    for region, state in subdivisions.items():
        calendar = holidays.country_holidays(country, subdiv = state, years = years)
        for day, name in calendar.items():
            rows.append({"region": region, "date": pd.to_datetime(day), "holiday": name})

    return pd.DataFrame(rows)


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
    df = df.copy()
    df["dow"] = df["date"].dt.dayofweek
    df["is_weekend"] = np.where((df["dow"] == 5 )| (df["dow"] == 6), 1, 0)
    df["month"] = df["date"].dt.month

    config = load_config()
    h = config["features"]["holidays"]
    if h["enabled"]:
        years = range(df["date"].dt.year.min(), df["date"].dt.year.max() + 1)
        table = holiday_table(h["subdivisions"], years, h["country"])
        flags = table[["region", "date", "holiday"]].assign(is_holiday=1)

        df = df.merge(flags, on=["date", "region"], how = "left")
        df["is_holiday"] = df["is_holiday"].fillna(0).astype(int)
    return df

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
    result = df.copy()
    for d in lag_days:
        lag_col = f"{col}_lag{d}d"
        earlier = df[["settlement_time", "region", col]].copy()
        earlier["settlement_time"] += pd.Timedelta(days = d)
        earlier = earlier.rename(columns = {col : lag_col})

        result = result.merge(earlier, on = ["settlement_time", "region"], how = "left", validate = "many_to_one", sort = False)

    return result


def add_previous_day_profile(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """For LEAR: add all 48 values of `col` on the previous day as columns f"{col}_prev_i01".. i48.

    For a row with target date D+1, column y_prev_i05 holds y at (date D, interval 5),
    whatever the row's own interval is.

    Hints:
        - wide = df.pivot_table(index=["region", "date"], columns="interval", values=col)
        - rename the 48 columns, shift the date index forward by one day, then merge on [region, date]
    """
    # pivot : long table -> grid
    result = df.copy()
    wide = df.pivot(index = ["region", "date"], columns="interval", values = col).reindex(columns = range(1, 49))
    wide.columns = [f"{col}_prev_i{i:02d}" for i in range(1, 49)]
    wide = wide.reset_index()
    wide["date"] += pd.Timedelta(days=1)

    return result.merge(wide, on = ["region", "date"], how = "left", validate = "many_to_one", sort = False)


# def add_previous_day_profile(df: pd.DataFrame, col: str) -> pd.DataFrame:
#     """For LEAR: add all 48 values of `col` on the previous day as columns f"{col}_prev_i01".. i48."""
#     # long -> wide: one row per (region, date), one column per interval
#     wide = (
#         df.set_index(["region", "date", "interval"])[col]   # Series with a 3-level index
#           .unstack("interval")                              # move the `interval` level into columns
#           .reindex(columns=range(1, 49))                    # always 48 columns, in order
#     )
#     wide.columns = [f"{col}_prev_i{i:02d}" for i in range(1, 49)]
#     wide = wide.reset_index()                    # region, date back to normal columns
#     wide["date"] += pd.Timedelta(days=1)         # day D's profile becomes a feature of day D+1

#     return df.merge(wide, on=["region", "date"], how="left", validate="many_to_one")


def merge_weather(df: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Left-merge temperature onto df by region and time.

    weather columns: region, time, temperature   (time = timestamp in AEST)
    Match weather.time to df.settlement_time. Check how many rows end up without temperature.
    """
    w30 = weather.set_index("time").groupby("region")["temperature"].apply(lambda s : s.resample("30min").interpolate()).reset_index()
    result = df.merge(w30, how="left", left_on=["region", "settlement_time"], right_on=["region", "time"], validate="many_to_one").drop(columns="time")
    print("Rows without temperatures: ", result["temperature"].isna().sum())
    return result
    raise NotImplementedError


def build_feature_table(prices: pd.DataFrame, weather: pd.DataFrame | None, cfg: dict) -> pd.DataFrame:
    f, t = cfg["features"], cfg["targets"]

    df = add_targets(prices, t["spike_threshold"], t["asinh_scale"])
    df = add_calendar_features(df)
    df = add_daily_lags(df, "y", f["price_lag_days"])
    df = add_daily_lags(df, "demand", f["demand_lag_days"]) 
    df = add_previous_day_profile(df, "y")
    if weather is not None:
        df = merge_weather(df, weather)

    handling = cfg["data"]["regime"]["handling"]
    if handling == "exclude":
        df = df[df["suspension"] == 0].reset_index(drop=True)
    elif handling != "dummy":            # "dummy": the existing 0/1 `suspension` column is the dummy
        raise ValueError(f"unknown regime handling: {handling!r}")
    return df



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



def lear_feature_columns(cfg: dict) -> list[str]:
    """LEAR candidates: all 48 values of the previous day + the ARX features + holiday flag.

    LASSO decides which ones to keep, separately for each interval.
    """
    cols = [f"y_prev_i{i:02d}" for i in range(1, 49)]
    cols += [c for c in arx_feature_columns(cfg) if c not in cols]
    if cfg["features"]["holidays"]["enabled"]:
        cols.append("is_holiday")
    return cols

def add_prev_day_blocks(df: pd.DataFrame, width: int = 4, col: str = "y") -> pd.DataFrame:
    """Average yesterday's 48 values in blocks of `width` half-hours -> 48 // width new columns.

    width=4: y_prev_b01 = mean(i01..i04) = 00:00-02:00, ..., y_prev_b12 = mean(i45..i48).
    skipna=False: a block with a missing half-hour becomes NaN (row dropped) instead of a
    silent average of 3 values.
    """
    if 48 % width:
        raise ValueError("width must divide 48")
    df = df.copy()
    for b in range(48 // width):
        src = [f"{col}_prev_i{i:02d}" for i in range(b * width + 1, (b + 1) * width + 1)]
        df[f"{col}_prev_b{b + 1:02d}"] = df[src].mean(axis=1, skipna=False)
    return df

def lear_variant_columns(cfg: dict, prev: str = "all") -> list[str]:
    """LEAR features with a different set of previous-day prices: 'all', 'odd' or 'block4'."""
    base = [c for c in lear_feature_columns(cfg) if not c.startswith("y_prev_i")]
    if prev == "all":
        prev_cols = [f"y_prev_i{i:02d}" for i in range(1, 49)]
    elif prev == "odd":
        prev_cols = [f"y_prev_i{i:02d}" for i in range(1, 49, 2)]     # 1, 3, ..., 47
    elif prev == "block4":
        prev_cols = [f"y_prev_b{b:02d}" for b in range(1, 13)]        # needs add_prev_day_blocks
    else:
        raise ValueError(f"unknown prev={prev!r}")
    return prev_cols + base

if __name__ == "__main__":

    config = load_config()
    df = pd.read_parquet(get_path(config, "interim")/ "prices_30min.parquet")
    add_targets(df, 10.0, 1.0 )

    ans = add_calendar_features(df)
    print(ans.columns)
    print(ans[ans["is_holiday"] == 1])

