"""Quantile ARX: linear quantile regression for the 5/25/50/75/95% forecasts (Task A).

For quantile tau, minimise the pinball (check) loss instead of squared error:
    rho_tau(u) = u * (tau - 1{u < 0}),   u = y - x'beta
tau = 0.5 gives median (LAD) regression.

Because asinh is monotone, the tau-quantile of price = sinh(tau-quantile of y): back-transforming
quantile forecasts is exact (unlike the mean).

Quantile crossing: separately fitted quantiles can cross (q25 > q50 for some rows).
The simple fix used here: sort each row's predicted quantiles (Chernozhukov et al. 2010, rearrangement).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class QuantileARX:
    def __init__(self, feature_cols: list[str], quantiles: list[float], target: str = "y",
                 per_interval: bool = True, alpha: float = 0.0):
        self.feature_cols = feature_cols
        self.quantiles = list(quantiles)
        self.target = target
        self.per_interval = per_interval
        self.alpha = alpha            # L1 penalty; 0 = plain quantile regression
        self.models_: dict = {}       # (interval, tau) -> fitted model

    def fit(self, df: pd.DataFrame) -> QuantileARX:
        """One linear quantile regression per (interval, tau).

        Hints:
            - sklearn.linear_model.QuantileRegressor(quantile=tau, alpha=self.alpha, solver="highs")
            - or statsmodels: smf.quantreg / sm.QuantReg(y, sm.add_constant(X)).fit(q=tau)
            - this is a linear program; ~1000 rows per interval fits in well under a second
        """
        raise NotImplementedError

    def predict_quantiles(self, df: pd.DataFrame) -> np.ndarray:
        """(n_rows, n_quantiles) array, asinh scale, each row sorted ascending (no crossing)."""
        raise NotImplementedError

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Point forecast = the median column (requires 0.5 in self.quantiles)."""
        raise NotImplementedError
