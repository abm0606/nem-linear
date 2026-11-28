"""LEAR: LASSO-Estimated AutoRegressive model (Lago, Marcjasz, De Schutter & Weron, 2021).

Same idea as ARX but with MANY candidate regressors, e.g. all 48 prices of each of days D, D-1,
D-2, D-6 (from add_previous_day_profile + lags), demand lags and calendar dummies, hundreds of
columns. The L1 penalty sets most coefficients to exactly zero, so the model picks its own lags.

    beta_hat = argmin  (1/2n) ||y - X beta||^2 + lambda * ||beta||_1

Penalty lambda is chosen by TIME-SERIES cross-validation (brief): folds respect time order.

Two things that matter in practice:
    1. Standardise features first (LASSO's penalty is scale dependent). Fit the scaler on the
       training rows only, inside fit().
    2. TimeSeriesSplit assumes rows are in time order: sort by settlement_time before fitting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


from sklearn.linear_model import LassoCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class LEAR:
    def __init__(self, feature_cols: list[str], target: str = "y", cv_splits: int = 5,
                 per_interval: bool = True):
        self.feature_cols = feature_cols
        self.target = target
        self.cv_splits = cv_splits
        self.per_interval = per_interval
        self.models_: dict = {}

    def fit(self, df: pd.DataFrame) -> LEAR:
        """Per interval: sklearn Pipeline(StandardScaler, LassoCV(cv=TimeSeriesSplit(cv_splits))).

        Hints:
            - from sklearn.pipeline import make_pipeline
            - from sklearn.preprocessing import StandardScaler
            - from sklearn.linear_model import LassoCV
            - from sklearn.model_selection import TimeSeriesSplit
            - after fitting, pipeline[-1].alpha_ is the chosen lambda and pipeline[-1].coef_ the
              (standardised) coefficients; count non-zeros to see how sparse the model is
        """
        self.models_ = {}
        cols = self.feature_cols
        data = df.dropna(subset=cols + [self.target])
        data = data.sort_values("date")

        def make_model():
            return make_pipeline(StandardScaler(), LassoCV(cv = TimeSeriesSplit(n_splits=self.cv_splits)))

        if self.per_interval:
            for h, g in data.groupby("interval"):
                self.models_[h] = make_model().fit(g[cols], g[self.target])
        else:
            self.models_["all"] = make_model().fit(data[cols], data[self.target])

        return self

        raise NotImplementedError

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Same contract as ARX.predict."""

        out = np.full(len(df), np.nan)
        X = df[self.feature_cols]
        valid = X.notna().all(axis=1).to_numpy()    # sklearn raises on NaN, so skip those rows
        if self.per_interval:
            for h in self.models_:
                check = (df["interval"] == h).to_numpy() & valid
                if check.any():
                    out[check] = self.models_[h].predict(X[check])
        else:
            if valid.any():
                out[valid] = self.models_["all"].predict(X[valid])

        return out
        raise NotImplementedError

    def selected_features(self, interval) -> list[str]:
        """Names of features with non-zero coefficient in the model for `interval`."""
        lasso = self.models_[interval][-1] 
        selected = []
        for name, c in zip(self.feature_cols, lasso.coef_):
            if c != 0:
                selected.append(name)
        return selected
        raise NotImplementedError
