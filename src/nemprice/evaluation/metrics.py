"""Forecast metrics (brief, Section 6.1). Implement from the formulas, using numpy only,
except pr_auc where scikit-learn is fine.

All metrics are computed on the ORIGINAL price scale (AUD/MWh), after inverse_asinh.
Functions should ignore pairs where either value is NaN (use a mask), and return a float.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from nemprice.config import load_config
from nemprice.schema import QUANTILE_COLUMNS


def mae(y_true, y_pred) -> float:
    """Mean absolute error: mean |y - yhat|."""
    y_true = np.asarray(y_true, dtype = float)
    y_pred = np.asarray(y_pred, dtype = float)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same length")
    error = np.abs(y_true - y_pred)
    return float(np.nanmean(error))


def rmse(y_true, y_pred) -> float:
    """Root mean squared error: sqrt(mean (y - yhat)^2)."""
    y_true = np.asarray(y_true, dtype = float)
    y_pred = np.asarray(y_pred, dtype = float)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same length")
    mse = np.nanmean((y_true - y_pred) ** 2)
    return float(np.sqrt(mse))


def pinball_loss(y_true, q_pred, tau: float) -> float:
    """Mean pinball loss for one quantile level tau.

        L_tau(y, q) = tau * (y - q)        if y >= q
                      (1 - tau) * (q - y)  if y <  q

    Check by hand: y=10, q=8,  tau=0.9 -> 1.8
                   y=10, q=12, tau=0.9 -> 0.2
    Hint: u = y - q; np.maximum(tau * u, (tau - 1) * u)
    """
    y_true = np.asarray(y_true, dtype = float)
    q_pred = np.asarray(q_pred, dtype = float)
    if y_true.shape != q_pred.shape:
        raise ValueError("y_true and q_pred must have the same length")

    L = tau * np.maximum(y_true - q_pred, 0) + (1 - tau) * np.maximum(q_pred - y_true, 0)
    return float(np.nanmean(L))


def mean_pinball_loss(y_true, Q_pred: np.ndarray, taus: list[float]) -> float:
    """Average pinball loss over all quantile levels. Q_pred shape (n, len(taus))."""
    Q_pred = np.asarray(Q_pred, dtype=float)
    if Q_pred.shape[1] != len(taus):
        raise ValueError("Q_pred needs one column per tau")
    losses = []
    for q, tau in zip(Q_pred.T, taus):      # .T -> loop over columns (one quantile level each)
        losses.append(pinball_loss(y_true, q, tau))
    return float(np.mean(losses))


def coverage(y_true, lower, upper) -> float:
    """Share of y inside [lower, upper]. For (q05, q95) this should be close to 0.90."""
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    ok = ~np.isnan(y_true) & ~np.isnan(lower) & ~np.isnan(upper)
    inside = (y_true[ok] >= lower[ok]) & (y_true[ok] <= upper[ok])
    return float(np.mean(inside))


def brier_score(y_binary, p) -> float:
    """mean (p - y)^2 for y in {0,1}. Lower is better; always predicting the base rate b scores b(1-b)."""
    y_binary = np.asarray(y_binary, dtype = float)
    p = np.asarray(p, dtype=float)
    if y_binary.shape != p.shape:
        raise ValueError("y_binary and p must have the same length")
    return float(np.nanmean((p - y_binary) ** 2))


def pr_auc(y_binary, p) -> float:
    """Average precision; random predictions score roughly the positive base rate."""
    y = np.asarray(y_binary, dtype=float)
    p = np.asarray(p, dtype=float)
    ok = ~np.isnan(y) & ~np.isnan(p)
    if y[ok].sum() == 0:
        return float("nan")          # no spikes in the data: PR-AUC is undefined
    return float(average_precision_score(y[ok], p[ok]))


def relative(metric_model: float, metric_baseline: float) -> float:
    """Relative metric, e.g. rMAE = MAE_model / MAE_naive. Below 1 means the model beats the baseline."""
    return float(metric_model / metric_baseline)


def score_table(out: pd.DataFrame, by: list[str] = ("region",)) -> pd.DataFrame:
    """Summary table from an output-schema DataFrame (see evaluation/output.py).

    For each group: n, MAE, RMSE, and, where those columns are filled, mean pinball loss,
    90% coverage, Brier score and PR-AUC (spike = y_true > threshold).
    Grouping keys are returned as columns. n counts all rows in the group; each
    metric ignores rows missing its required values. Unsupported metrics are NaN.
    The spike threshold is read from config/config.yaml.
    """
    by = list(by)
    metric_cols = ["n", "mae", "rmse", "mean_pinball_loss", "coverage_90", "brier_score", "pr_auc"]
    threshold = load_config()["targets"]["spike_threshold"]
    groups = out.groupby(by, dropna=False, observed=True) if by else [((), out)]
    rows = []

    for key, group in groups:
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(by, key))
        for name in metric_cols:
            row[name] = np.nan
        row["n"] = len(group)
        y = group["y_true"]

        point = group.dropna(subset=["y_true", "y_hat"])
        if not point.empty:
            row["mae"] = mae(point["y_true"], point["y_hat"])
            row["rmse"] = rmse(point["y_true"], point["y_hat"])


        # This calculates the pinball loss for each available quantile column,
        # using rows where both the actual price and prediction exist.
        losses = []
        for col in QUANTILE_COLUMNS:
            if col in group:
                valid = y.notna() & group[col].notna()
                if valid.any():
                    tau = int(col[1:]) / 100
                    losses.append(pinball_loss(y[valid], group.loc[valid, col], tau))
        if losses:
            row["mean_pinball_loss"] = float(np.mean(losses))

        if {"q05", "q95"}.issubset(group.columns):
            interval = group.dropna(subset=["y_true", "q05", "q95"])
            if not interval.empty:
                row["coverage_90"] = coverage(interval["y_true"], interval["q05"], interval["q95"])

        if "p_spike" in group:
            spikes = group.dropna(subset=["y_true", "p_spike"])
            if not spikes.empty:
                binary = (spikes["y_true"] > threshold).to_numpy(dtype=int)
                row["brier_score"] = brier_score(binary, spikes["p_spike"])
                row["pr_auc"] = pr_auc(binary, spikes["p_spike"])

        rows.append(row)

    return pd.DataFrame(rows, columns=by + metric_cols)
