import pandas as pd
import pytest

from nemprice.data.split import assign_split, get_split


def test_boundaries_are_inclusive_and_chronological(cfg):
    dates = pd.Series(pd.to_datetime([
        "2021-10-01", "2024-09-30", "2024-10-01", "2025-09-30", "2025-10-01", "2026-09-30",
        "2021-09-30", "2026-10-01",
    ]))
    labels = assign_split(dates, cfg["split"])
    assert labels.iloc[:6].tolist() == ["train", "train", "val", "val", "test", "test"]
    assert labels.iloc[6:].isna().all(), "dates outside the sample get no label"


def test_splits_do_not_overlap(cfg):
    dates = pd.Series(pd.date_range("2021-10-01", "2026-09-30", freq="D"))
    labels = assign_split(dates, cfg["split"])
    assert labels.notna().all()
    last_train = dates[labels == "train"].max()
    first_val = dates[labels == "val"].min()
    last_val = dates[labels == "val"].max()
    first_test = dates[labels == "test"].min()
    assert last_train < first_val and last_val < first_test


def test_get_split_refuses_test_by_default(cfg):
    df = pd.DataFrame({"date": pd.to_datetime(["2025-12-01"]), "y": [1.0]})
    with pytest.raises(ValueError):
        get_split(df, "test", cfg["split"])
    assert len(get_split(df, "test", cfg["split"], allow_test=True)) == 1


def test_get_split_returns_only_that_split(cfg):
    df = pd.DataFrame({"date": pd.to_datetime(["2023-01-01", "2025-01-01"]), "y": [1.0, 2.0]})
    assert get_split(df, "val", cfg["split"])["y"].tolist() == [2.0]
