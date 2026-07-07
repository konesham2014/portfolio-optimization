import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.arima_model import fit_arima, difference, undifference


def test_difference_and_undifference_are_inverses():
    y = np.array([10.0, 12.0, 11.0, 15.0, 20.0, 18.0])
    d1 = difference(y, 1)
    rebuilt = undifference(d1, y[:-len(d1)], 1)
    # undifference should reconstruct the tail of the original series
    np.testing.assert_allclose(rebuilt, y[1:], atol=1e-6)


def test_fit_arima_forecast_shape_and_finiteness():
    rng = np.random.default_rng(0)
    y = 100 + np.cumsum(rng.normal(0.05, 1.0, 300))
    result = fit_arima(y, order=(2, 1, 1), forecast_steps=10)
    assert result["forecast"].shape == (10,)
    assert np.all(np.isfinite(result["forecast"]))
    assert np.isfinite(result["aic"])


def test_fit_arima_forecast_stays_in_plausible_range():
    rng = np.random.default_rng(3)
    y = 50 + np.cumsum(rng.normal(0.0, 0.5, 200))
    result = fit_arima(y, order=(1, 1, 0), forecast_steps=20)
    # forecast shouldn't explode to absurd values for a near-flat random walk
    assert np.all(np.abs(result["forecast"]) < 10 * y.max())
