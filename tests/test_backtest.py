"""The most important test in the repo: proves the backtest never trains on the future.

The SpyModel's "prediction" is simply the last date it was trained on, so each forecast row
tells us exactly what information the model had.
"""

import numpy as np
import pandas as pd
import pytest

from nemprice.evaluation.backtest import rolling_origin
from tests.conftest import make_half_hourly


class SpyModel:
    fits = 0

    def fit(self, df):
        SpyModel.fits += 1
        self.last_train_date = df["date"].max()
        self.first_train_date = df["date"].min()
        return self

    def predict(self, df):
        return np.full(len(df), self.last_train_date.value, dtype="int64")

    def predict_window(self, df):
        return np.column_stack([np.full(len(df), self.first_train_date.value, dtype="int64"),
                                np.full(len(df), self.last_train_date.value, dtype="int64")])


def one_region():
    return make_half_hourly(days=30, regions=("NSW1",))


def test_every_forecast_day_is_predicted_once():
    out = rolling_origin(one_region(), SpyModel, "2022-01-11", "2022-01-20")
    assert out["date"].nunique() == 10
    assert len(out) == 10 * 48
    assert not out.duplicated(["date", "interval"]).any()


def test_daily_refit_trains_up_to_the_day_before():
    out = rolling_origin(one_region(), SpyModel, "2022-01-11", "2022-01-20", refit_every=1)
    last_train = pd.to_datetime(out["pred"])
    assert ((out["date"] - last_train) == pd.Timedelta(days=1)).all()


def test_refit_every_k_days_never_sees_the_future():
    SpyModel.fits = 0
    out = rolling_origin(one_region(), SpyModel, "2022-01-11", "2022-01-20", refit_every=3)
    assert SpyModel.fits == 4                       # days 0, 3, 6, 9 of the loop
    last_train = pd.to_datetime(out["pred"])
    assert (last_train < out["date"]).all()
    assert ((out["date"] - last_train) <= pd.Timedelta(days=3)).all()


def test_rolling_window_limits_training_history():
    out = rolling_origin(one_region(), SpyModel, "2022-01-21", "2022-01-25",
                         train_window_days=7, predict_method="predict_window",
                         output_names=("first", "last"))
    first = pd.to_datetime(out["first"])
    last = pd.to_datetime(out["last"])
    assert ((last - first) == pd.Timedelta(days=6)).all()   # exactly 7 days of history
    assert ((out["date"] - last) == pd.Timedelta(days=1)).all()


def test_missing_forecast_days_keep_calendar_refit_schedule():
    df = one_region()
    df = df[df["date"] != pd.Timestamp("2022-01-14")]
    SpyModel.fits = 0
    out = rolling_origin(df, SpyModel, "2022-01-11", "2022-01-16", refit_every=3)
    assert SpyModel.fits == 2
    assert len(out) == 5 * 48
    # A refit still occurs on Jan 14, despite there being no rows to predict.
    jan15 = out[out["date"] == pd.Timestamp("2022-01-15")]
    assert (pd.to_datetime(jan15["pred"]) == pd.Timestamp("2022-01-13")).all()


def test_each_refit_uses_a_fresh_model_and_preserves_input():
    models = []

    def factory():
        model = SpyModel()
        models.append(model)
        return model

    df = one_region().sample(frac=1.0, random_state=0)
    original = df.copy(deep=True)
    out = rolling_origin(df, factory, "2022-01-11", "2022-01-15", refit_every=2)
    assert len(models) == 3
    assert len({id(model) for model in models}) == 3
    pd.testing.assert_frame_equal(df, original)
    for day, group in out.groupby("date"):
        pd.testing.assert_frame_equal(group[df.columns], df[df["date"] == day])


@pytest.mark.parametrize("start,end", [
    ("2022-02-01", "2022-02-02"),
    ("2022-01-20", "2022-01-19"),
])
def test_empty_forecast_range_returns_output_columns(start, end):
    df = one_region()
    out = rolling_origin(df, SpyModel, start, end, output_names=("forecast",))
    assert out.empty
    assert out.columns.tolist() == df.columns.tolist() + ["forecast"]


@pytest.mark.parametrize("kwargs", [
    {"refit_every": 0},
    {"train_window_days": 0},
    {"output_names": ()},
    {"output_names": ("first", "last")},
    {"predict_method": "predict_window", "output_names": ("only_one",)},
])
def test_invalid_options_or_prediction_shapes_raise(kwargs):
    with pytest.raises(ValueError):
        rolling_origin(one_region(), SpyModel, "2022-01-11", "2022-01-12", **kwargs)
