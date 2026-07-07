import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def approx(a, b, rel=1e-6):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-12)

from src.utils import (mae, rmse, mape, adf_test, annualize_return,
                        annualize_vol, sharpe_ratio, historical_var, max_drawdown)


def test_mae_rmse_zero_for_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    assert mae(y, y) == 0.0
    assert rmse(y, y) == 0.0


def test_mape_reasonable():
    y_true = np.array([100.0, 200.0])
    y_pred = np.array([110.0, 190.0])
    m = mape(y_true, y_pred)
    assert 5.0 < m < 10.0


def test_adf_detects_stationary_vs_nonstationary():
    rng = np.random.default_rng(0)
    stationary = pd.Series(rng.standard_normal(500))
    nonstationary = pd.Series(np.cumsum(rng.standard_normal(500)))
    r_stat = adf_test(stationary, "stationary")
    r_nonstat = adf_test(nonstationary, "random walk")
    assert r_stat["stationary_at_5%"] is True
    assert r_nonstat["stationary_at_5%"] is False


def test_annualize_return_and_vol_scale_correctly():
    rng = np.random.default_rng(1)
    daily = rng.normal(0.001, 0.02, 1000)
    ann_ret = annualize_return(daily)
    ann_vol = annualize_vol(daily)
    assert approx(ann_ret, np.mean(daily) * 252)
    assert approx(ann_vol, np.std(daily, ddof=1) * np.sqrt(252))


def test_sharpe_ratio_zero_vol_returns_zero():
    flat = np.zeros(10)
    assert sharpe_ratio(flat) == 0.0


def test_historical_var_is_positive_for_losses():
    rng = np.random.default_rng(2)
    daily = rng.normal(0, 0.02, 2000)
    var95 = historical_var(daily, 0.05)
    assert var95 > 0


def test_max_drawdown_is_nonpositive():
    curve = np.array([1.0, 1.1, 0.9, 1.05, 0.8, 1.2])
    dd = max_drawdown(curve)
    assert dd <= 0
    assert approx(dd, (0.8 / 1.1) - 1)
