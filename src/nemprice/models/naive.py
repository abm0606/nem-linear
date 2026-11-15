"""Seasonal naive baseline: forecast = same half-hour one week earlier.  (Provided, as the
reference example of the model interface.)

The brief requires every metric to be reported relative to this baseline (rMAE = MAE / MAE_naive).
Method 6 owns the official baseline; you need your own copy to compute relative metrics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class SeasonalNaive:
    def __init__(self, lag_col: str = "y_lag7d"):
        self.lag_col = lag_col

    def fit(self, df: pd.DataFrame) -> SeasonalNaive:
        # Nothing to learn. Still check the column exists so errors appear early.
        if self.lag_col not in df.columns:
            raise KeyError(f"missing feature column {self.lag_col!r}")
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.lag_col].to_numpy(dtype=float)
