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
from sklearn.linear_model import QuantileRegressor


class QuantileARX:
    def __init__(self, feature_cols: list[str], quantiles: list[float], target: str = "y",
                 per_interval: bool = True, alpha: float = 0.0):
        self.feature_cols = feature_cols
        self.quantiles = sorted(quantiles)
        if not self.quantiles or any(not 0 < tau < 1 for tau in self.quantiles):
            raise ValueError("quantiles must contain levels strictly between 0 and 1")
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
        self.models_ = {}
        data = df.dropna(subset=self.feature_cols + [self.target])
        if data.empty:
            raise ValueError("No training rows with complete features and target")

        groups = data.groupby("interval") if self.per_interval else [("all", data)]
        for h, group in groups:
            for tau in self.quantiles:

                model = QuantileRegressor(quantile=tau, alpha=self.alpha, solver="highs")
                self.models_[(h, tau)] = model.fit(group[self.feature_cols], group[self.target])

        return self

    def predict_quantiles(self, df: pd.DataFrame) -> np.ndarray:
        """Predictions in increasing quantile order; missing features/intervals give NaN.

        Returns an (n_rows, n_quantiles) array on the asinh scale. Each row is
        sorted ascending to prevent quantile crossing.
        """
        out = np.full((len(df), len(self.quantiles)), np.nan)
        X = df[self.feature_cols]
        # boolean mask indicating which rows have no missing features
        valid = X.notna().all(axis=1).to_numpy()
        intervals = df["interval"].unique() if self.per_interval else ["all"]

        for h in intervals:
            mask = valid.copy()
            if self.per_interval:
                mask &= (df["interval"] == h).to_numpy()
            if not mask.any() or (h, self.quantiles[0]) not in self.models_:
                continue
            for j, tau in enumerate(self.quantiles):
                out[mask, j] = self.models_[(h, tau)].predict(X.loc[mask])

        return np.sort(out, axis=1)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Point forecast = the median column (requires 0.5 in self.quantiles)."""
        if 0.5 not in self.quantiles:
            raise ValueError("Point predictions require the 0.5 quantile")
        return self.predict_quantiles(df)[:, self.quantiles.index(0.5)]
