"""Raw AEMO rows -> clean 30-minute table.

Pipeline (each step is one function, each has a test):
    parse_raw -> aggregate_to_30min -> add_date_interval -> flag_regimes
    (check_completeness is a diagnostic you run and read, not a transformation)

Key facts from the brief:
    - SETTLEMENTDATE marks the END of each interval, in AEST (UTC+10, no daylight saving)
    - Data is 5-minute since 1 Oct 2021; we aggregate to 30 minutes (48 intervals per day)
    - The 30-min interval ending 00:30 contains the 5-min rows ending 00:05, 00:10, ..., 00:30
    - The interval ending 00:00 on day D+1 is interval 48 of day D (not interval 0 of D+1!)
"""

from __future__ import annotations

import pandas as pd


def parse_raw(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Rename and type the raw AEMO columns.

    Input columns:  REGION, SETTLEMENTDATE ("2021/10/01 00:05:00"), TOTALDEMAND, RRP, PERIODTYPE
    Output columns: region (str), settlement_time (datetime64), rrp (float), demand (float)
                    sorted by region then settlement_time, duplicates removed.

    Hints:
        - pd.to_datetime(..., format="%Y/%m/%d %H:%M:%S")   (an explicit format is faster and safer)
        - df.rename(columns={...}); keep only the four columns you need
        - check duplicates with df.duplicated(["region", "settlement_time"]).sum() before dropping;
          if there are many, find out why rather than silently dropping
    """

    df = df_raw.rename(columns = {"SETTLEMENTDATE" : "settlement_time", "TOTALDEMAND": "demand"})
    df.columns = df.columns.str.strip().str.lower()
    df = df.astype({'region': 'string', 'rrp': 'float64', 'demand': 'float64'})

    df['settlement_time'] = pd.to_datetime(df["settlement_time"], format="%Y/%m/%d %H:%M:%S")
    df = df[['region', 'settlement_time', 'rrp', 'demand']]

    duplicates = df.duplicated(["region", "settlement_time"]).sum()
    print(f"Duplicated: {duplicates}")
    df = df.drop_duplicates(subset = ["region", "settlement_time"], keep = "last")
    df = df.sort_values(["region", "settlement_time"]).reset_index(drop = True)
    return df


def aggregate_to_30min(df: pd.DataFrame) -> pd.DataFrame:
    """Average 5-minute rows into 30-minute intervals, per region, labelled by interval END.

    Input:  region, settlement_time (5-min, end of interval), rrp, demand
    Output: region, settlement_time (30-min, end of interval), rrp, demand, n_obs
            n_obs = number of 5-min rows averaged (6 if complete)

    Example: 5-min rows ending 00:05..00:30 with rrp 1..6  ->  one row ending 00:30 with rrp 3.5

    Hints:
        - groupby("region") then resample("30min", on="settlement_time", closed="right", label="right")
        - closed="right", label="right" is exactly "(t-30min, t], labelled t". Work out on paper why.
        - .agg(rrp=("rrp", "mean"), demand=("demand", "mean"), n_obs=("rrp", "size"))
        - resample creates empty bins for gaps -> drop rows where n_obs == 0
    """

    df = df.groupby("region")
    result = df.resample("30min", on="settlement_time", closed = "right", label = "right").agg(rrp = ("rrp", "mean"), demand = ("demand", "mean"), n_obs = ("rrp", "size")).reset_index()

    return result[result["n_obs"] > 0].reset_index(drop = True)


def add_date_interval(df: pd.DataFrame) -> pd.DataFrame:
    """Add the trading `date` and `interval` (1..48) from settlement_time (end of interval).

    Examples:
        2022-01-01 00:30 -> date 2022-01-01, interval 1
        2022-01-01 12:00 -> date 2022-01-01, interval 24
        2022-01-02 00:00 -> date 2022-01-01, interval 48

    `date` must be datetime64 at midnight (not a python date object), so it compares with pd.Timestamp.

    Hints:
        - shift back by 30 minutes first: the interval START tells you the day unambiguously
        - start = settlement_time - 30min;  date = start.dt.normalize()
        - interval = (minutes since midnight of start) // 30 + 1
    """
    df = df.copy()
    half_hour = pd.Timedelta("30min")
    start = df["settlement_time"] - half_hour
    df["date"] = start.dt.normalize()
    df["interval"] = (start - df["date"]) // half_hour + 1
    return df


def check_completeness(df: pd.DataFrame) -> pd.DataFrame:
    """Diagnostic on the 30-min table (output of aggregate_to_30min): per region, expected vs
    actual rows and how many intervals are incomplete.

    Output: one row per region with columns
        region, first, last, expected, actual, n_missing, n_incomplete (n_obs < 6)

    Hints:
        - expected = len(pd.date_range(first, last, freq="30min"))
        - this function's job is to make problems visible; print it and read it
    """
    if "n_obs" not in df.columns:
        raise KeyError("check_completeness needs the 30-min table with n_obs; "
                       "run aggregate_to_30min first")
    rows = []
    for region, g in df.groupby("region"):
        first = min(g["settlement_time"])
        last = max(g["settlement_time"])
        expected = len(pd.date_range(first, last, freq="30min"))
        actual = g["settlement_time"].nunique()
        rows.append({
            "region": region,
            "first": first,
            "last": last,
            "expected": expected,
            "actual": actual,
            "n_missing": expected - actual,
            "n_incomplete":( g["n_obs"] < 6).sum()
        })
    return pd.DataFrame(rows)


def flag_regimes(df: pd.DataFrame, suspension_start: str, suspension_end: str) -> pd.DataFrame:
    """Add regime columns (requires the `date` column from add_date_interval).

    Adds:
        suspension  int 0/1: date within [suspension_start, suspension_end] inclusive
        fy          int: Australian financial year, labelled by the year it ENDS
                         (2022-06-30 -> 2022, 2022-07-01 -> 2023). The price cap changes each 1 July,
                         so fy lets a model absorb level shifts between cap regimes.

    Hints:
        - df["date"].between(start, end) is inclusive on both sides by default
        - fy = year + (month >= 7)
    """
    df = df.copy()
    df['suspension'] = df["date"].between(suspension_start, suspension_end).astype(int)
    df['fy'] = df["date"].dt.year + (df["date"].dt.month >= 7).astype("int")
    return df

if __name__ == "__main__":
    from nemprice.config import get_path, load_config
    from nemprice.data.aemo import load_raw

    cfg = load_config()
    regime = cfg["data"]["regime"]
    parsed = parse_raw(load_raw(get_path(cfg, "raw_aemo"), regions=["SA1"]))

    hh = aggregate_to_30min(parsed)
    print(check_completeness(hh))
    hh = add_date_interval(hh)
    hh = flag_regimes(hh, regime["suspension_start"], regime["suspension_end"])

    print(hh.groupby(["region", "date"]).size().value_counts())   # 48 for almost every day
    print(hh.groupby("fy")["rrp"].agg(["count", "mean", "max"]))
    print(hh.loc[hh["suspension"] == 1, "date"].agg(["min", "max", "nunique"]))
