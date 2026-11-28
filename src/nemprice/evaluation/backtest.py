"""Rolling-origin evaluation (brief, Section 6.1).

    for each forecast day F in [start, end]:
        train on all rows with date <= F - 1 day      (optionally only the last `window` days)
        predict all 48 rows with date == F
    move forward one day

No random k-fold on time series: it lets the model train on the future of the days it is tested on.

Refitting every day is the ideal, but 48 regressions x 365 days x 5 regions adds up, so
`refit_every` lets you refit every k days and reuse the model in between. The forecasts still use
the newest lagged features every day, because features are columns of the forecast-day rows.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def rolling_origin(
    df: pd.DataFrame,
    model_factory: Callable[[], object],
    start: str,
    end: str,
    refit_every: int = 1,
    train_window_days: int | None = None,
    predict_method: str = "predict",
    output_names: tuple[str, ...] = ("pred",),
) -> pd.DataFrame:
    """Run the backtest on ONE region's feature table.

    Args:
        df: feature table for one region, with a `date` column (datetime64, midnight).
        model_factory: zero-argument function returning a NEW unfitted model,
                       e.g. lambda: ARX(feature_cols). A new model per refit avoids state leaking.
        start, end: first and last forecast day (inclusive).
        refit_every: refit on forecast days 0, k, 2k, ... of the loop (k = refit_every).
        train_window_days: None = expanding window; otherwise train on dates in
                           (F - 1 - window, F - 1], i.e. the last `window` days before F.
        predict_method: name of the model method to call, e.g. "predict", "predict_quantiles",
                        "predict_proba". getattr(model, predict_method)(rows)
        output_names: column name(s) for the prediction. If the method returns a 2-D array
                      (quantiles), give one name per column.

    Returns:
        The forecast-day rows (all original columns) plus the prediction column(s),
        for every date in [start, end] that has rows.

    Hints:
        - days = pd.date_range(start, end, freq="D")
        - for i, F in enumerate(days): if i % refit_every == 0: model = model_factory().fit(train)
        - collect each day's frame in a list; pd.concat at the end
        - the test in tests/test_backtest.py uses a "spy" model to prove you never train on F or later
    """
    if refit_every < 1:
        raise ValueError("refit_every must be positive")
    if train_window_days is not None and train_window_days < 1:
        raise ValueError("train_window_days must be positive or None")
    if not output_names:
        raise ValueError("output_names must contain at least one column name")

    def training_rows(df, F, train_window_days=None):
        """Rows the model may see when forecasting day F: dates up to F - 1 day."""
        last = F - pd.Timedelta(days=1)
        mask = df["date"] <= last
        if train_window_days is not None:
            mask &= df["date"] > last - pd.Timedelta(days=train_window_days)
        return df[mask]

    def attach_predictions(rows, pred, output_names):
        rows = rows.copy()
        pred = np.asarray(pred)
        if pred.ndim == 1:
            if len(output_names) != 1 or len(pred) != len(rows):
                raise ValueError("Prediction shape must match forecast rows and output_names")
            rows[output_names[0]] = pred
        elif pred.ndim == 2 and pred.shape == (len(rows), len(output_names)):
            for j, name in enumerate(output_names):
                rows[name] = pred[:, j]
        else:
            raise ValueError("Prediction shape must match forecast rows and output_names")

        return rows

    days = pd.date_range(start, end, freq="D")
    results = []
    model = None
    for i, F in enumerate(days):
        if i % refit_every == 0:
            model = model_factory().fit(training_rows(df, F, train_window_days))
        rows = df[df["date"] == F]
        if rows.empty:
            continue

        # calls the model’s prediction method, choosing the method by its name
        pred = getattr(model, predict_method)(rows)
        results.append(attach_predictions(rows, pred, output_names))

    if not results:
        empty = df.iloc[:0].copy()
        for name in output_names:
            empty[name] = pd.Series(index=empty.index, dtype=float)
        return empty

    return pd.concat(results)
