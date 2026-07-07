import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data_loader import _simulate_market_data, TICKERS


def test_simulated_data_has_all_tickers_and_columns():
    data = _simulate_market_data(seed=1)
    for t in TICKERS:
        assert t in data
        for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
            assert col in data[t].columns


def test_simulated_prices_are_positive_and_bounded():
    data = _simulate_market_data(seed=2)
    for t in TICKERS:
        close = data[t]["Close"].dropna()
        assert (close > 0).all()
        assert close.max() < 5000  # sanity bound, no runaway compounding


def test_simulated_data_is_reproducible_with_seed():
    d1 = _simulate_market_data(seed=99)
    d2 = _simulate_market_data(seed=99)
    for t in TICKERS:
        np.testing.assert_allclose(d1[t]["Close"].values, d2[t]["Close"].values)
