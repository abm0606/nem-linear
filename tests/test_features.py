import numpy as np
import pandas as pd

from nemprice.config import load_config
from nemprice.features.build import (
    add_calendar_features,
    add_daily_lags,
    add_previous_day_profile,
    add_targets,
    merge_weather,
)


def test_add_targets():
    df = pd.DataFrame({"rrp": [-50.0, 0.0, 299.9, 300.0, 300.1, 15000.0]})
    out = add_targets(df, spike_threshold=300.0)
    np.testing.assert_allclose(out["y"], np.arcsinh(df["rrp"]))
    assert out["spike"].tolist() == [0, 0, 0, 0, 1, 1]  # strictly greater than 300


def test_calendar_features():
    # region is needed because add_calendar_features also merges per-state public holidays
    df = pd.DataFrame({
        "region": ["NSW1", "NSW1", "NSW1"],
        "date": pd.to_datetime(["2022-01-01", "2022-01-03", "2022-07-15"]),
    })
    out = add_calendar_features(df)
    assert len(out) == len(df)                       # holiday merge must not add or drop rows
    assert out["dow"].tolist() == [5, 0, 4]          # Sat, Mon, Fri
    assert out["is_weekend"].tolist() == [1, 0, 0]
    assert out["month"].tolist() == [1, 1, 7]
    # Holidays are optional (config: features.holidays.enabled); check them only when switched on.
    # NSW: 1 Jan 2022 = New Year's Day; 3 Jan = New Year's Day (observed); 15 Jul = normal day
    if load_config()["features"]["holidays"]["enabled"]:
        assert out["is_holiday"].tolist() == [1, 1, 0]
    else:
        assert "is_holiday" not in out.columns


def test_daily_lag_values(half_hourly):
    out = add_daily_lags(half_hourly, "rrp", [1, 7])
    nsw = out[out["region"] == "NSW1"].reset_index(drop=True)
    # day 1 has no lag-1 history; from day 2 on, lag1d equals the value 48 rows earlier
    assert nsw.loc[:47, "rrp_lag1d"].isna().all()
    np.testing.assert_allclose(nsw.loc[48:, "rrp_lag1d"], nsw.loc[:len(nsw) - 49, "rrp"])
    assert nsw.loc[: 7 * 48 - 1, "rrp_lag7d"].isna().all()
    assert nsw.loc[7 * 48:, "rrp_lag7d"].notna().all()


def test_daily_lag_does_not_mix_regions(half_hourly):
    out = add_daily_lags(half_hourly, "rrp", [1])
    sa = out[out["region"] == "SA1"].reset_index(drop=True)
    assert sa.loc[:47, "rrp_lag1d"].isna().all(), "SA1's first day must not borrow NSW1 values"


def test_daily_lag_aligns_by_time_not_row_position(half_hourly):
    nsw = half_hourly[half_hourly["region"] == "NSW1"].reset_index(drop=True)
    gap_time = nsw.loc[60, "settlement_time"]
    with_gap = nsw.drop(index=60).reset_index(drop=True)

    out = add_daily_lags(with_gap, "rrp", [1]).set_index("settlement_time")
    one_day = pd.Timedelta(days=1)
    assert np.isnan(out.loc[gap_time + one_day, "rrp_lag1d"]), "lag of a missing time must be NaN"
    t = nsw.loc[61, "settlement_time"]
    assert out.loc[t + one_day, "rrp_lag1d"] == nsw.loc[61, "rrp"]


def test_previous_day_profile(half_hourly):
    out = add_previous_day_profile(half_hourly, "rrp")
    prof_cols = [f"rrp_prev_i{h:02d}" for h in range(1, 49)]
    assert all(c in out.columns for c in prof_cols)
    assert len(out) == len(half_hourly), "must not add or drop rows"

    nsw = half_hourly[half_hourly["region"] == "NSW1"]
    day2 = pd.Timestamp("2022-01-02")
    value_day1_i05 = nsw.loc[(nsw["date"] == day2 - pd.Timedelta(days=1)) & (nsw["interval"] == 5), "rrp"].item()
    rows_day2 = out[(out["region"] == "NSW1") & (out["date"] == day2)]
    assert len(rows_day2) == 48
    assert (rows_day2["rrp_prev_i05"] == value_day1_i05).all(), "every row of D+1 sees all of day D"
    first_day = out[(out["region"] == "NSW1") & (out["date"] == pd.Timestamp("2022-01-01"))]
    assert first_day[prof_cols].isna().all().all()


def test_merge_weather(half_hourly):
    w = half_hourly[["region", "settlement_time"]].rename(columns={"settlement_time": "time"})
    w = w.assign(temperature=np.arange(len(w), dtype=float))
    out = merge_weather(half_hourly, w)
    assert len(out) == len(half_hourly)
    assert out["temperature"].notna().all()
    np.testing.assert_allclose(out.sort_index()["temperature"], np.arange(len(w)))
