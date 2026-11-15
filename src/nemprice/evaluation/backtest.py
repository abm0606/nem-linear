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
    raise NotImplementedError
