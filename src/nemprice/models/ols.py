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
        X = np.asarray(X, dtype = float)
        if self.fit_intercept:
            Xd = np.column_stack((np.ones(X.shape[0]), X))
        else:
            Xd = X

        
        beta = np.linalg.lstsq(Xd, y, rcond = None)[0]
        residuals = y - Xd @ beta
        RSS = np.sum(residuals ** 2)

        self.n_, p_total = Xd.shape
        self.sigma2_ = RSS / (self.n_ - p_total)
        self.se_ = np.sqrt(np.diag(self.sigma2_ * np.linalg.pinv(Xd.T @ Xd)))

        if self.fit_intercept:
            self.intercept_ = beta[0]
            self.coef_ = beta[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = beta[:]

        return self
        raise NotImplementedError

    def predict(self, X) -> np.ndarray:
        """X @ coef_ + intercept_."""
        X = np.asarray(X, dtype = float)
        return X @ self.coef_ + self.intercept_
        raise NotImplementedError

    def summary(self, feature_names: list[str] | None = None) -> pd.DataFrame:
        if feature_names is None:
            feature_names = [f"x{i}" for i in range(1, len(self.coef_) + 1)]
        if self.fit_intercept:
            params = np.r_[self.intercept_, self.coef_]      # lines up with se_
            index = ["const", *feature_names]
        else:
            params = self.coef_
            index = list(feature_names)
        return pd.DataFrame({"coef": params, "se": self.se_, "t": params / self.se_}, index=index)