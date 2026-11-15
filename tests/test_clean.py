import numpy as np
import pandas as pd
import pytest

from nemprice.data.clean import (
    add_date_interval,
    aggregate_to_30min,
    check_completeness,
    flag_regimes,
    parse_raw,
)

# ---------- parse_raw ----------

def test_parse_raw_columns_and_types(raw_5min):
    df = parse_raw(raw_5min)
    assert list(df.columns) == ["region", "settlement_time", "rrp", "demand"]
    assert pd.api.types.is_datetime64_any_dtype(df["settlement_time"])
    assert df["settlement_time"].iloc[0] == pd.Timestamp("2022-01-01 00:05")
    assert df["rrp"].dtype == float


def test_parse_raw_sorts_and_drops_duplicates(raw_5min):
    messy = pd.concat([raw_5min.iloc[::-1], raw_5min.iloc[:3]], ignore_index=True)
    df = parse_raw(messy)
    assert len(df) == len(raw_5min)
    assert df["settlement_time"].is_monotonic_increasing


# ---------- aggregate_to_30min ----------

def test_aggregate_labels_by_interval_end(raw_5min):
    df = aggregate_to_30min(parse_raw(raw_5min))
    # 5-min rows ending 00:05..00:30 have rrp 1..6 -> mean 3.5, labelled 00:30
    # 5-min rows ending 00:35..01:00 have rrp 7..12 -> mean 9.5, labelled 01:00
    assert df["settlement_time"].tolist() == [pd.Timestamp("2022-01-01 00:30"),
                                              pd.Timestamp("2022-01-01 01:00")]
    np.testing.assert_allclose(df["rrp"], [3.5, 9.5])
    np.testing.assert_allclose(df["demand"], [350.0, 950.0])
    assert df["n_obs"].tolist() == [6, 6]


def test_aggregate_keeps_regions_separate(raw_5min):
    other = raw_5min.assign(REGION="SA1", RRP=raw_5min["RRP"] * 10)
    df = aggregate_to_30min(parse_raw(pd.concat([raw_5min, other])))
    assert len(df) == 4
    sa = df[df["region"] == "SA1"].sort_values("settlement_time")
    np.testing.assert_allclose(sa["rrp"], [35.0, 95.0])


def test_aggregate_reports_incomplete_interval(raw_5min):
    df = aggregate_to_30min(parse_raw(raw_5min.drop(index=[2, 3])))  # two 5-min rows missing
    assert df["n_obs"].tolist() == [4, 6]


# ---------- add_date_interval ----------

@pytest.mark.parametrize("ts, date, interval", [
    ("2022-01-01 00:30", "2022-01-01", 1),
    ("2022-01-01 01:00", "2022-01-01", 2),
    ("2022-01-01 12:00", "2022-01-01", 24),
    ("2022-01-01 23:30", "2022-01-01", 47),
    ("2022-01-02 00:00", "2022-01-01", 48),   # the classic off-by-one trap
])
def test_date_interval_edge_cases(ts, date, interval):
    df = pd.DataFrame({"region": ["NSW1"], "settlement_time": [pd.Timestamp(ts)], "rrp": [1.0]})
    out = add_date_interval(df)
    assert out["date"].iloc[0] == pd.Timestamp(date)
    assert out["interval"].iloc[0] == interval


def test_full_day_has_each_interval_once():
    times = pd.date_range("2022-03-01 00:30", periods=48, freq="30min")
    out = add_date_interval(pd.DataFrame({"region": "NSW1", "settlement_time": times, "rrp": 0.0}))
    assert (out["date"] == pd.Timestamp("2022-03-01")).all()
    assert sorted(out["interval"]) == list(range(1, 49))


# ---------- check_completeness ----------

def test_check_completeness_counts_missing(half_hourly):
    df = half_hourly.assign(n_obs=6).drop(index=[5, 6])  # two NSW1 rows missing
    rep = check_completeness(df).set_index("region")
    assert rep.loc["NSW1", "n_missing"] == 2
    assert rep.loc["SA1", "n_missing"] == 0
    assert rep.loc["SA1", "expected"] == rep.loc["SA1", "actual"]
    assert rep.loc["NSW1", "n_incomplete"] == 0          # reads n_obs, does not re-aggregate


def test_check_completeness_counts_incomplete(half_hourly):
    df = half_hourly.assign(n_obs=6)
    df.loc[df.index[:3], "n_obs"] = 4
    rep = check_completeness(df).set_index("region")
    assert rep["n_incomplete"].sum() == 3


def test_flag_regimes_does_not_modify_input():
    df = pd.DataFrame({"date": pd.to_datetime(["2022-06-15"]), "rrp": 0.0})
    flag_regimes(df, "2022-06-12", "2022-06-24")
    assert list(df.columns) == ["date", "rrp"]


# ---------- flag_regimes ----------

def test_flag_regimes_suspension_and_financial_year():
    dates = pd.to_datetime(["2022-06-11", "2022-06-12", "2022-06-24", "2022-06-25",
                            "2022-06-30", "2022-07-01"])
    df = pd.DataFrame({"date": dates, "rrp": 0.0})
    out = flag_regimes(df, "2022-06-12", "2022-06-24")
    assert out["suspension"].tolist() == [0, 1, 1, 0, 0, 0]
    assert out["fy"].tolist() == [2022, 2022, 2022, 2022, 2022, 2023]
