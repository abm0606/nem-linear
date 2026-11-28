import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from sklearn.metrics import average_precision_score

from nemprice.models.arx import ARX
from nemprice.models.lear import LEAR
from nemprice.models.logistic import SpikeLogit, fit_logistic_newton, sigmoid
from nemprice.models.naive import SeasonalNaive
from nemprice.models.quantile import QuantileARX


def interval_panel(days=200, seed=0, n_extra=0):
    """y = a_h + 0.6 * x1 - 0.3 * x2 + noise, with a different intercept a_h per interval."""
    rng = np.random.default_rng(seed)
    n = days * 48
    interval = np.tile(np.arange(1, 49), days)
    a = np.linspace(-2, 2, 48)[interval - 1]
    X = rng.normal(size=(n, 2 + n_extra))
    y = a + 0.6 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(0, 0.1, n)
    df = pd.DataFrame(X, columns=[f"x{i + 1}" for i in range(X.shape[1])])
    df["interval"] = interval
    df["date"] = np.repeat(pd.date_range("2022-01-01", periods=days).to_numpy(), 48)
    df["y"] = y
    return df


# ---------- SeasonalNaive (provided; passes from day one) ----------

def test_seasonal_naive_returns_lag_column():
    df = pd.DataFrame({"y_lag7d": [1.0, np.nan, 3.0]})
    pred = SeasonalNaive().fit(df).predict(df)
    np.testing.assert_array_equal(pred, [1.0, np.nan, 3.0])


# ---------- ARX ----------

def test_arx_per_interval_learns_interval_intercepts():
    df = interval_panel()
    m = ARX(["x1", "x2"]).fit(df)
    assert len(m.models_) == 48
    pred = m.predict(df)
    assert np.sqrt(np.mean((pred - df["y"]) ** 2)) < 0.12


def test_arx_single_model_cannot_capture_interval_effects():
    df = interval_panel()
    rmse_per = np.sqrt(np.mean((ARX(["x1", "x2"]).fit(df).predict(df) - df["y"]) ** 2))
    rmse_one = np.sqrt(np.mean((ARX(["x1", "x2"], per_interval=False).fit(df).predict(df) - df["y"]) ** 2))
    assert rmse_one > 3 * rmse_per


def test_arx_predict_keeps_row_order_and_nan():
    df = interval_panel(days=50)
    m = ARX(["x1", "x2"]).fit(df)
    shuffled = df.sample(frac=1.0, random_state=0)
    np.testing.assert_allclose(m.predict(shuffled), m.predict(df.loc[shuffled.index]))
    shuffled.iloc[0, shuffled.columns.get_loc("x1")] = np.nan
    pred = m.predict(shuffled)
    assert np.isnan(pred[0]) and np.isfinite(pred[1:]).all()


def test_arx_fit_ignores_rows_with_missing_lags():
    df = interval_panel(days=50)
    df.loc[:47, "x1"] = np.nan   # first day has no lag history, like real data
    ARX(["x1", "x2"]).fit(df)    # must not raise


# ---------- LEAR ----------

def test_lear_selects_the_true_regressors():
    df = interval_panel(days=150, n_extra=18)   # x1, x2 matter; x3..x20 are noise
    cols = [f"x{i}" for i in range(1, 21)]
    m = LEAR(cols, cv_splits=3).fit(df)
    pred = m.predict(df)
    assert np.sqrt(np.mean((pred - df["y"]) ** 2)) < 0.15
    chosen = [m.selected_features(h) for h in range(1, 49)]
    assert all("x1" in c and "x2" in c for c in chosen), "true regressors kept in every interval"
    assert np.mean([len(c) for c in chosen]) <= 8, "the L1 penalty should drop most of the 18 noise columns"


# ---------- QuantileARX ----------

def test_quantiles_are_sorted_and_cover():
    df = interval_panel(days=60)
    taus = [0.05, 0.25, 0.5, 0.75, 0.95]
    m = QuantileARX(["x1", "x2"], taus).fit(df)
    Q = m.predict_quantiles(df)
    assert Q.shape == (len(df), 5)
    assert np.all(np.diff(Q, axis=1) >= 0), "no quantile crossing"
    inside = (df["y"] >= Q[:, 0]) & (df["y"] <= Q[:, 4])
    assert 0.85 < inside.mean() < 0.95, "q05-q95 should cover about 90%"
    np.testing.assert_allclose(m.predict(df), Q[:, 2])


@pytest.mark.parametrize("per_interval", [True, False])
def test_quantile_predictions_preserve_rows_and_missing_features(per_interval):
    df = interval_panel(days=20)
    df = df[df["interval"].isin([1, 2])]
    df.iloc[0, df.columns.get_loc("x1")] = np.nan
    model = QuantileARX(["x1", "x2"], [0.95, 0.5, 0.05], per_interval=per_interval).fit(df)
    shuffled = df.sample(frac=1.0, random_state=1)
    predictions = model.predict_quantiles(shuffled)

    assert predictions.shape == (len(shuffled), 3)
    assert model.quantiles == [0.05, 0.5, 0.95]
    missing = shuffled["x1"].isna().to_numpy()
    assert np.isnan(predictions[missing]).all()
    assert np.isfinite(predictions[~missing]).all()
    assert (np.diff(predictions[~missing], axis=1) >= 0).all()
    expected = pd.DataFrame(model.predict_quantiles(df), index=df.index).loc[shuffled.index]
    np.testing.assert_allclose(predictions, expected.to_numpy(), equal_nan=True)
    np.testing.assert_allclose(model.predict(shuffled), predictions[:, 1], equal_nan=True)
    assert model.predict_quantiles(df.iloc[:0]).shape == (0, 3)


def test_quantile_refit_discards_old_intervals_and_median_is_required():
    df = interval_panel(days=15)
    df = df[df["interval"].isin([1, 2])]
    model = QuantileARX(["x1", "x2"], [0.25]).fit(df)
    model.fit(df[df["interval"] == 1])
    assert set(model.models_) == {(1, 0.25)}
    assert np.isnan(model.predict_quantiles(df[df["interval"] == 2])).all()
    with pytest.raises(ValueError, match="0.5"):
        model.predict(df)


# ---------- logistic ----------

def test_sigmoid_is_numerically_stable():
    with np.errstate(over="raise"):
        out = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    np.testing.assert_allclose(out, [0.0, 0.5, 1.0])


def test_newton_matches_statsmodels_logit():
    rng = np.random.default_rng(3)
    X = sm.add_constant(rng.normal(size=(3000, 2)))
    p = 1 / (1 + np.exp(-(X @ np.array([-2.0, 1.5, -0.5]))))
    y = rng.binomial(1, p)
    ours = fit_logistic_newton(X, y)
    ref = sm.Logit(y, X).fit(disp=0).params
    np.testing.assert_allclose(ours, ref, rtol=1e-6)


def test_spike_logit_beats_random_on_rare_events():
    rng = np.random.default_rng(4)
    n = 20000
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    p = 1 / (1 + np.exp(-(-5.5 + 1.5 * df["x1"])))       # roughly 1-2% positives
    df["spike"] = rng.binomial(1, p)
    m = SpikeLogit(["x1", "x2"]).fit(df)
    prob = m.predict_proba(df)
    assert prob.shape == (n,) and np.all((prob >= 0) & (prob <= 1))
    base_rate = df["spike"].mean()
    assert average_precision_score(df["spike"], prob) > 3 * base_rate
