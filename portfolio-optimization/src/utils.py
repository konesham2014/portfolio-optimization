"""Shared helper functions used by Tasks 1-5."""
import numpy as np
import pandas as pd


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)


def adf_test(series, name=""):
    """A dependency-free Augmented Dickey-Fuller test (regression form):
    delta_y_t = alpha + beta*t + gamma*y_{t-1} + sum(delta_i * dy_{t-i}) + e_t
    H0: gamma = 0 (unit root / non-stationary).
    Returns a dict with the test statistic, an approximate p-value looked up
    from MacKinnon's critical-value table, and lag order used.
    """
    y = np.asarray(series.dropna())
    n = len(y)
    lags = int(np.round(12 * (n / 100) ** 0.25))  # Schwert rule of thumb
    dy = np.diff(y)

    # Build regressors: dy_t on [1, t, y_{t-1}, dy_{t-1..t-lags}]
    rows = []
    target = []
    for i in range(lags, len(dy)):
        row = [1.0, float(i), y[i]]  # const, trend, lagged level
        for L in range(1, lags + 1):
            row.append(dy[i - L])
        rows.append(row)
        target.append(dy[i])
    X = np.array(rows)
    yv = np.array(target)

    beta_hat, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta_hat
    dof = X.shape[0] - X.shape[1]
    sigma2 = resid @ resid / dof
    XtX_inv = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(sigma2 * XtX_inv))
    gamma_idx = 2
    t_stat = beta_hat[gamma_idx] / se[gamma_idx]

    # MacKinnon (1994) approximate critical values, constant+trend, large-n
    crit = {"1%": -3.96, "5%": -3.41, "10%": -3.12}
    if t_stat < crit["1%"]:
        p_approx = "<0.01"
    elif t_stat < crit["5%"]:
        p_approx = "<0.05"
    elif t_stat < crit["10%"]:
        p_approx = "<0.10"
    else:
        p_approx = ">0.10"

    return {
        "series": name,
        "adf_stat": float(t_stat),
        "n_lags": lags,
        "n_obs": len(yv),
        "crit_1%": crit["1%"],
        "crit_5%": crit["5%"],
        "crit_10%": crit["10%"],
        "p_value_approx": p_approx,
        "stationary_at_5%": bool(t_stat < crit["5%"]),
    }


def annualize_return(daily_returns, periods=252):
    return float(np.mean(daily_returns) * periods)


def annualize_vol(daily_returns, periods=252):
    return float(np.std(daily_returns, ddof=1) * np.sqrt(periods))


def sharpe_ratio(daily_returns, rf_annual=0.04, periods=252):
    rf_daily = rf_annual / periods
    excess = np.asarray(daily_returns) - rf_daily
    if np.std(excess, ddof=1) == 0:
        return 0.0
    return float(np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(periods))


def historical_var(daily_returns, alpha=0.05):
    """Historical (non-parametric) Value at Risk, expressed as a positive
    daily loss fraction at the given confidence level."""
    return float(-np.percentile(np.asarray(daily_returns), alpha * 100))


def max_drawdown(cum_returns):
    """cum_returns: array of cumulative growth factors (e.g., 1.0, 1.05, ...)."""
    cum_returns = np.asarray(cum_returns)
    running_max = np.maximum.accumulate(cum_returns)
    drawdown = cum_returns / running_max - 1.0
    return float(drawdown.min())
