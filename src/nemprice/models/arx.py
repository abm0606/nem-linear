"""ARX: AutoRegressive model with eXogenous inputs (brief, Method 1).

    y_{D+1,h} = a_h + sum_d phi_{h,d} y_{D+1-d, h} + sum_d gamma_{h,d} demand_{D+1-d, h}
                + delta_h temperature_{D+1,h} + calendar terms + e

Standard practice in electricity price forecasting: fit a SEPARATE regression for each of the
48 half-hours (per_interval=True). The 17:30 price behaves differently from the 03:00 price,
and 48 small models capture that without interaction terms.

Uses your from-scratch OLS (models/ols.py). Fit one ARX per region (the backtest loops regions).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from .ols import OLS

class ARX:
    def __init__(self, feature_cols: list[str], target: str = "y", per_interval: bool = True):
        self.feature_cols = feature_cols
        self.target = target
        self.per_interval = per_interval
        self.models_: dict = {}   # interval -> fitted OLS  (or {"all": OLS} if not per_interval)

    def fit(self, df: pd.DataFrame) -> ARX:
        """Fit one OLS per interval on rows where target and all features are non-NaN.

        Hints:
            - data = df.dropna(subset=self.feature_cols + [self.target])
            - for h, g in data.groupby("interval"): self.models_[h] = OLS().fit(g[cols], g[target])
            - if per_interval is False, fit a single model on everything under key "all"
        """
        # every new run is a new model
        self.models_ = {}
        data = df.dropna(subset= self.feature_cols + [self.target])
        if self.per_interval:
            for h, g in data.groupby("interval"):
                self.models_[h] = OLS().fit(g[self.feature_cols],g[self.target])
        else:
            self.models_["all"] = OLS().fit(data[self.feature_cols], data[self.target])

        return self
        raise NotImplementedError

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """One prediction per row of df, in df's row order (asinh scale).

        Rows with any NaN feature get NaN.
        Hints:
            - out = np.full(len(df), np.nan)
            - loop over intervals; use a boolean mask (df["interval"] == h).to_numpy() to place results
        """
        out = np.full(len(df), np.nan)
        X = df[self.feature_cols]
        if self.per_interval:
            for h in self.models_:
                check = ( df["interval"] == h).to_numpy()
                out[check] = self.models_[h].predict(X[check])
        else:
            out = self.models_["all"].predict(X)

        return out    
        raise NotImplementedError
