"""The most important test in the repo: proves the backtest never trains on the future.

The SpyModel's "prediction" is simply the last date it was trained on, so each forecast row
tells us exactly what information the model had.
"""

import numpy as np
import pandas as pd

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
