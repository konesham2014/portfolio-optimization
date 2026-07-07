"""
arima_model.py
==============
A dependency-free ARIMA(p, d, q) implementation.

SANDBOX NOTE: `statsmodels` and `pmdarima` cannot be installed here (no
outbound internet access to PyPI). This module implements ARIMA "by hand"
with numpy only, using the classical two-stage Hannan-Rissanen procedure:

  1. Difference the series `d` times to induce stationarity.
  2. Fit a long AR(k) to the differenced series via OLS to obtain a
     proxy for the innovations (residuals).
  3. Regress the differenced series on its own lags (p) AND the lagged
     proxy residuals (q) to obtain the final AR and MA coefficients.

Grid search over (p, d, q) is scored with AIC on the residual variance,
mirroring what `auto_arima` would do. On a normal machine with internet
access you would simply swap this module's `fit_arima` calls for
`pmdarima.auto_arima(...)` — the calling code in the notebook/scripts is
written so that swap is a one-line change (see comments in
scripts/task2_modeling.py).
"""
import numpy as np


def difference(x, d):
    for _ in range(d):
        x = np.diff(x)
    return x


def undifference(diffed_forecast, history, d):
    """Invert `d` rounds of differencing to bring forecasts back to level."""
    result = np.asarray(diffed_forecast, dtype=float)
    hist = list(history)
    for order in range(d, 0, -1):
        # reconstruct the (order-1)-th difference series tail we need
        base = hist
        for _ in range(order - 1):
            base = np.diff(base)
        last_val = base[-1]
        cum = np.cumsum(result) + last_val
        result = cum
    return result


def _lag_matrix(x, lags):
    n = len(x)
    X = np.zeros((n - lags, lags))
    for L in range(1, lags + 1):
        X[:, L - 1] = x[lags - L: n - L]
    y = x[lags:]
    return X, y


def fit_arima(series, order, forecast_steps):
    """Fit ARIMA(p,d,q) via Hannan-Rissanen and forecast `forecast_steps` ahead.

    Returns dict(fitted=..., forecast=..., aic=..., params=...).
    """
    p, d, q = order
    y = np.asarray(series, dtype=float)
    dy = difference(y, d)

    # Stage 1: long AR proxy to get residuals
    k = max(p, q, 1) + 5
    k = min(k, len(dy) - 5)
    X1, y1 = _lag_matrix(dy, k)
    X1c = np.column_stack([np.ones(len(y1)), X1])
    beta1, *_ = np.linalg.lstsq(X1c, y1, rcond=None)
    resid_proxy = y1 - X1c @ beta1
    # pad residual proxy to align length with dy (first k are unknown -> 0)
    resid_full = np.concatenate([np.zeros(k), resid_proxy])

    # Stage 2: regress dy_t on p AR lags of dy and q MA lags of resid_proxy
    start = max(p, q)
    n = len(dy)
    rows, target = [], []
    for i in range(start, n):
        row = [1.0]
        for L in range(1, p + 1):
            row.append(dy[i - L])
        for L in range(1, q + 1):
            row.append(resid_full[i - L])
        rows.append(row)
        target.append(dy[i])
    X2 = np.array(rows)
    y2 = np.array(target)
    beta2, *_ = np.linalg.lstsq(X2, y2, rcond=None)
    fitted2 = X2 @ beta2
    resid2 = y2 - fitted2

    n_obs = len(y2)
    n_params = len(beta2)
    sse = float(resid2 @ resid2)
    sigma2 = sse / max(n_obs, 1)
    aic = n_obs * np.log(sigma2 + 1e-12) + 2 * n_params if n_obs > 0 else np.inf

    const = beta2[0]
    ar_coefs = beta2[1:1 + p]
    ma_coefs = beta2[1 + p:1 + p + q]

    # Forecast forward on the differenced scale, then undifference
    dy_hist = list(dy)
    resid_hist = list(resid_full) + [0.0] * 0
    # extend resid_full for indexing convenience during forecasting (future resid = 0, expectation)
    resid_ext = list(resid_full)

    preds = []
    for _ in range(forecast_steps):
        ar_part = sum(ar_coefs[L - 1] * dy_hist[-L] for L in range(1, p + 1)) if p > 0 else 0.0
        ma_part = sum(ma_coefs[L - 1] * resid_ext[-L] for L in range(1, q + 1)) if q > 0 else 0.0
        pred = const + ar_part + ma_part
        preds.append(pred)
        dy_hist.append(pred)
        resid_ext.append(0.0)  # expected future shock is 0

    level_forecast = undifference(preds, y, d)

    return {
        "order": order,
        "aic": float(aic),
        "params": {"const": float(const), "ar": ar_coefs.tolist(), "ma": ma_coefs.tolist()},
        "fitted_diff": fitted2,
        "residuals_diff": resid2,
        "forecast": np.asarray(level_forecast, dtype=float),
    }


def auto_arima_grid(series, forecast_steps, p_range=range(0, 4), d_range=(1,), q_range=range(0, 3)):
    """Grid-search (p,d,q) by AIC — a hand-rolled stand-in for
    `pmdarima.auto_arima`."""
    best = None
    for d in d_range:
        for p in p_range:
            for q in q_range:
                if p == 0 and q == 0:
                    continue
                try:
                    res = fit_arima(series, (p, d, q), forecast_steps)
                except Exception:
                    continue
                if best is None or res["aic"] < best["aic"]:
                    best = res
    return best
