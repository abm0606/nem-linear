"""Ordinary least squares FROM SCRATCH with numpy, the core of ARX.

Write this yourself; it's the main exercise connecting the repo to your statistics courses.

Model:      y = X beta + e
Estimator:  beta_hat = argmin ||y - X beta||^2 = (X'X)^{-1} X'y
Residual variance:  s^2 = RSS / (n - p)       (p counts the intercept)
Classical SE:       se(beta_hat) = sqrt(diag(s^2 (X'X)^{-1}))

Numerical advice: do NOT compute inv(X'X) to get beta. Use np.linalg.lstsq (QR/SVD based).
You still need (X'X)^{-1} for standard errors: np.linalg.pinv(X.T @ X) is fine here.

Time-series caveat (from the inference side): classical SEs assume uncorrelated, homoskedastic
errors. Electricity residuals are neither, so these SEs are too small. For inference you'd use
HAC (Newey-West) SEs; compare yours with statsmodels' cov_type="HAC" as an extension.
For forecasting, beta_hat is what matters; SEs are for interpretation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class OLS:
    def __init__(self, fit_intercept: bool = True):
        self.fit_intercept = fit_intercept
        self.coef_: np.ndarray | None = None      # slopes, shape (p,)
        self.intercept_: float = 0.0
        self.se_: np.ndarray | None = None        # SEs in the same order as [intercept, *coef]
        self.sigma2_: float | None = None         # residual variance s^2
        self.n_: int | None = None

    def fit(self, X, y) -> OLS:
        """Estimate coefficients. X: (n, p) array or DataFrame; y: (n,) array or Series.

        Steps:
            1. convert to float numpy arrays (np.asarray(X, dtype=float))
            2. if fit_intercept: prepend a column of ones (np.column_stack)
            3. beta = np.linalg.lstsq(Xd, y, rcond=None)[0]
            4. residuals, s^2 = RSS / (n - p_total), se = sqrt(diag(s^2 * pinv(Xd'Xd)))
            5. store intercept_ (beta[0]) and coef_ (beta[1:]) separately
        """
        raise NotImplementedError

    def predict(self, X) -> np.ndarray:
        """X @ coef_ + intercept_."""
        raise NotImplementedError

    def summary(self, feature_names: list[str] | None = None) -> pd.DataFrame:
        """Table with columns: coef, se, t   (t = coef / se). Index: "const" then feature names."""
        raise NotImplementedError
