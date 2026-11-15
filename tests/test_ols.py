"""Your from-scratch OLS is checked against known truth and against statsmodels."""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from nemprice.models.ols import OLS


def test_recovers_true_coefficients(regression_data):
    X, y = regression_data
    m = OLS().fit(X, y)
    assert abs(m.intercept_ - 2) < 0.05
    np.testing.assert_allclose(m.coef_, [3, -1], atol=0.05)


def test_matches_statsmodels_coefficients_and_standard_errors(regression_data):
    X, y = regression_data
    ours = OLS().fit(X, y)
    ref = sm.OLS(y, sm.add_constant(X)).fit()
    np.testing.assert_allclose(np.r_[ours.intercept_, ours.coef_], ref.params, rtol=1e-8)
    np.testing.assert_allclose(ours.se_, ref.bse, rtol=1e-6)
    np.testing.assert_allclose(ours.sigma2_, ref.scale, rtol=1e-8)


def test_predict(regression_data):
    X, y = regression_data
    m = OLS().fit(X, y)
    pred = m.predict(X)
    assert pred.shape == (len(y),)
    assert np.mean((y - pred) ** 2) < 0.3  # noise variance is 0.25


def test_accepts_dataframe_and_series(regression_data):
    X, y = regression_data
    m = OLS().fit(pd.DataFrame(X, columns=["a", "b"]), pd.Series(y))
    np.testing.assert_allclose(m.coef_, [3, -1], atol=0.05)


def test_without_intercept():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 1))
    y = 4 * X[:, 0] + rng.normal(0, 0.1, 500)
    m = OLS(fit_intercept=False).fit(X, y)
    assert m.intercept_ == 0.0
    assert abs(m.coef_[0] - 4) < 0.02


def test_summary_table(regression_data):
    X, y = regression_data
    s = OLS().fit(X, y).summary(["x1", "x2"])
    assert list(s.index) == ["const", "x1", "x2"]
    assert list(s.columns) == ["coef", "se", "t"]
    np.testing.assert_allclose(s["t"], s["coef"] / s["se"])
