"""Logistic regression for spike probabilities (Task B: P(price > 300 AUD/MWh)).

Two parts:
    1. fit_logistic_newton: maximum likelihood FROM SCRATCH via Newton-Raphson (= IRLS).
       Statistical Inference course material, in code.
    2. SpikeLogit: the production version using scikit-learn, with the model interface.

Log-likelihood:  l(beta) = sum_i [ y_i x_i'beta - log(1 + exp(x_i'beta)) ]
Gradient:        X'(y - p)                     p = sigmoid(X beta)
Hessian:         -X' W X                       W = diag(p (1 - p))
Newton step:     beta <- beta + (X'WX)^{-1} X'(y - p)

Class imbalance: spikes are ~1% of intervals. Accuracy is useless (always predicting "no spike"
scores 99%). Evaluate with Brier score and PR-AUC. class_weight="balanced" shifts the intercept
and inflates probabilities: it may raise PR-AUC but hurts calibration (Brier). Try both and compare.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from scipy.special import expit

def sigmoid(z):
    """1 / (1 + exp(-z)). Watch out for overflow with large negative z; np.exp(-z) can overflow.
    Hint: scipy.special.expit is the numerically safe version, or write it with np.where."""
    return expit(z)


def fit_logistic_newton(X: np.ndarray, y: np.ndarray, max_iter: int = 50, tol: float = 1e-8) -> np.ndarray:
    """MLE of beta by Newton-Raphson. X must already contain an intercept column if you want one.

    Returns beta, shape (p,).
    Stop when the max absolute change in beta is below tol.

    Hints:
        - start at beta = zeros
        - solve the linear system with np.linalg.solve(H, g) instead of inverting H
        - if it diverges: (perfect) separation; the MLE doesn't exist. Add a tiny ridge term
          (X'WX + lambda I) or stop and inspect the data.
    """
    
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    beta = np.zeros(X.shape[1])

    for _ in range(max_iter):
        p = sigmoid(X @ beta)
        weights = p * (1 - p)

        gradient = X.T @ (y - p)
        H = X.T @ (weights[:, None] * X)  # X'WX, negative Hessian

        step = np.linalg.solve(H, gradient)
        beta = beta + step

        if np.max(np.abs(step)) < tol:
            return beta

    raise RuntimeError("Newton-Raphson did not converge")


class SpikeLogit:
    def __init__(self, feature_cols: list[str], target: str = "spike", C: float = 1.0,
                 class_weight: str | None = None):
        self.feature_cols = feature_cols
        self.target = target
        self.C = C                      # inverse L2 penalty strength (sklearn convention)
        self.class_weight = class_weight
        self.model_ = None

    def fit(self, df: pd.DataFrame) -> SpikeLogit:
        """Pipeline(StandardScaler, LogisticRegression(C=..., class_weight=..., max_iter=1000)).

        One model for all intervals is a reasonable start (add interval dummies or sin/cos of
        time-of-day as features). Spikes are too rare for 48 separate models in small regions.
        """
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("logistic", LogisticRegression(
                C = self.C,
                class_weight= self.class_weight,
                max_iter = 1000,
            )),
        ])
        data = df.dropna(subset=self.feature_cols + [self.target])
        self.model_ = model.fit(data[self.feature_cols], data[self.target])
        return self

        raise NotImplementedError

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """P(spike) per row, shape (n_rows,). Hint: model.predict_proba(X)[:, 1]"""
        X = df[self.feature_cols]
        return self.model_.predict_proba(X)[:, 1]
        raise NotImplementedError
