import numpy as np
import pandas as pd

from nemprice.features.transforms import asinh_transform, inverse_asinh


def test_zero_maps_to_zero():
    assert asinh_transform(0.0) == 0.0


def test_handles_negative_prices_and_is_odd():
    x = np.array([-1000.0, -50.0, -1.0, 1.0, 50.0, 1000.0])
    z = asinh_transform(x)
    assert np.all(np.isfinite(z))
    np.testing.assert_allclose(asinh_transform(-x), -z)


def test_roundtrip_with_scale():
    x = pd.Series([-1000.0, -3.2, 0.0, 45.0, 300.0, 17500.0])
    for scale in (1.0, 50.0):
        np.testing.assert_allclose(inverse_asinh(asinh_transform(x, scale), scale), x, rtol=1e-10)


def test_scale_definition():
    np.testing.assert_allclose(asinh_transform(100.0, scale=10.0), np.arcsinh(10.0))


def test_monotone():
    x = np.linspace(-1000, 20000, 500)
    assert np.all(np.diff(asinh_transform(x)) > 0)
