"""Forecast metrics (brief, Section 6.1). Implement from the formulas, using numpy only,
except pr_auc where scikit-learn is fine.

All metrics are computed on the ORIGINAL price scale (AUD/MWh), after inverse_asinh.
Functions should ignore pairs where either value is NaN (use a mask), and return a float.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true, y_pred) -> float:
    """Mean absolute error: mean |y - yhat|."""
    raise NotImplementedError


def rmse(y_true, y_pred) -> float:
    """Root mean squared error: sqrt(mean (y - yhat)^2)."""
    raise NotImplementedError


def pinball_loss(y_true, q_pred, tau: float) -> float:
    """Mean pinball loss for one quantile level tau.

        L_tau(y, q) = tau * (y - q)        if y >= q
                      (1 - tau) * (q - y)  if y <  q

    Check by hand: y=10, q=8,  tau=0.9 -> 1.8
                   y=10, q=12, tau=0.9 -> 0.2
    Hint: u = y - q; np.maximum(tau * u, (tau - 1) * u)
    """
    raise NotImplementedError


def mean_pinball_loss(y_true, Q_pred: np.ndarray, taus: list[float]) -> float:
    """Average pinball loss over all quantile levels. Q_pred shape (n, len(taus))."""
    raise NotImplementedError


def coverage(y_true, lower, upper) -> float:
    """Share of y inside [lower, upper]. For (q05, q95) this should be close to 0.90."""
    raise NotImplementedError


def brier_score(y_binary, p) -> float:
    """mean (p - y)^2 for y in {0,1}. Lower is better; always predicting the base rate b scores b(1-b)."""
    raise NotImplementedError


def pr_auc(y_binary, p) -> float:
    """Area under the precision-recall curve. A random classifier scores the base rate (~0.01).
    Hint: sklearn.metrics.average_precision_score"""
    raise NotImplementedError


def relative(metric_model: float, metric_baseline: float) -> float:
    """Relative metric, e.g. rMAE = MAE_model / MAE_naive. Below 1 means the model beats the baseline."""
    raise NotImplementedError


def score_table(out: pd.DataFrame, by: list[str] = ("region",)) -> pd.DataFrame:
    """Summary table from an output-schema DataFrame (see evaluation/output.py).

    For each group: n, MAE, RMSE, and, where those columns are filled, mean pinball loss,
    90% coverage, Brier score and PR-AUC (spike = y_true > threshold).
    Write a test for this one yourself (tests/test_metrics.py has a placeholder).
    """
    raise NotImplementedError
