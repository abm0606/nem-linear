"""Variance-stabilising transform for prices (brief, Section 2.3).

Why asinh and not log: prices can be negative (floor -1000 AUD/MWh), log is undefined there.
asinh(x) = log(x + sqrt(x^2 + 1)) behaves like log(2x) for large x, is roughly linear near 0,
and is odd: asinh(-x) = -asinh(x).

Models are fitted on z = asinh(price / scale); forecasts are mapped back with scale * sinh(z).
Note: back-transforming a forecast of the MEAN of z does not give the mean of price
(Jensen's inequality). For MAE-type point forecasts this is usually ignored; for quantiles it is
exact, because asinh is monotone. Worth one sentence in the report.
"""

from __future__ import annotations

import numpy as np


def asinh_transform(x, scale: float = 1.0):
    """z = asinh(x / scale). Works on scalars, numpy arrays and pandas Series.

    Hint: np.arcsinh
    """
    return np.arcsinh(x / scale)


def inverse_asinh(z, scale: float = 1.0):
    """x = scale * sinh(z), the exact inverse of asinh_transform.

    Hint: np.sinh
    """
    return scale * np.sinh(z)


# Extension (optional): Uniejewski, Weron & Ziel (2018) normalise prices by the median and MAD
# of the training window before asinh. If you want it, add a small class with
# fit(x_train) / transform(x) / inverse(z), storing median and MAD from the training data only.
