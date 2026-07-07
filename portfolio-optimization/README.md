# Time Series Forecasting for Portfolio Management Optimization
### GMF Investments — Week 9 Challenge

Forecasting TSLA and using Modern Portfolio Theory to optimize a TSLA/BND/SPY portfolio,
validated with a historical backtest.

## ⚠️ Sandbox / environment note (read first)

This repository was built and executed in a sandboxed environment **with no outbound
internet access**, so several packages that need to reach external servers or PyPI could not
be installed or used live: `yfinance`, `statsmodels`, `pmdarima`, `tensorflow`, and
`PyPortfolioOpt`. Every affected module was written to **try the real library first and fall
back automatically** to a dependency-free, from-scratch implementation if it's missing:

| Task | Real tool (works out-of-the-box if you have internet / packages) | Fallback used in this run |
|---|---|---|
| Data | `yfinance.download()` | Calibrated synthetic OHLCV generator anchored to real, publicly documented TSLA/BND/SPY price milestones (`src/data_loader.py`) |
| ARIMA | `pmdarima.auto_arima` + `statsmodels` | Hand-rolled ARIMA via the Hannan-Rissanen method, numpy only (`src/arima_model.py`) |
| LSTM | `tensorflow.keras` `LSTM` layers | `sklearn.neural_network.MLPRegressor` on 60-day sliding windows (`src/sequence_model.py`) — a ready-to-paste Keras version is included as a commented reference at the bottom of that file |
| MPT / Efficient Frontier | `PyPortfolioOpt` | `scipy.optimize.minimize` (SLSQP) doing the identical mean-variance math (`scripts/task4_portfolio_optimization.py`) |

**To run this for real:** `pip install -r requirements.txt` on a machine with internet access.
`src/data_loader.py` will detect `yfinance` and pull live data automatically; the ARIMA/LSTM/MPT
code paths are structured so swapping in the real libraries needs no changes elsewhere in the
pipeline. Delete `data/processed/combined_ohlcv.csv` to force a fresh pull instead of the cache.

All numbers, plots, and conclusions in the reports below were produced by **actually running**
this code end-to-end in this sandbox — nothing is hand-typed or hypothetical, it's simply
running against the calibrated synthetic dataset instead of a live Yahoo Finance pull.

## Project structure

```
portfolio-optimization/
├── data/processed/            # cached dataset + cleaned prices/returns (generated)
├── notebooks/
│   └── portfolio_optimization_analysis.ipynb   # Task 1 EDA + walkthrough of Tasks 2-5
├── src/                        # importable library code
│   ├── data_loader.py          # Task 1 — fetch/simulate OHLCV data
│   ├── utils.py                 # metrics, ADF test, risk metrics (used everywhere)
│   ├── arima_model.py          # Task 2/3 — hand-rolled ARIMA
│   └── sequence_model.py       # Task 2 — LSTM-substitute (MLP on windows)
├── scripts/                    # one script per task, runnable end-to-end
│   ├── task1_eda.py
│   ├── task2_modeling.py
│   ├── task3_forecast_future.py
│   ├── task4_portfolio_optimization.py
│   └── task5_backtest.py
├── outputs/
│   ├── figures/                 # all 10 PNG charts (see list below)
│   └── task*_summary.json       # machine-readable results per task
├── reports/
│   ├── Interim_Report.md / .docx
│   └── Final_Investment_Memo.md / .docx
├── tests/                       # unit tests for utils/data_loader/arima_model
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
python3 scripts/task1_eda.py                    # EDA, cleaning, stationarity, risk metrics
python3 scripts/task2_modeling.py                # ARIMA + LSTM-substitute, train/test compare
python3 scripts/task3_forecast_future.py         # 12-month forecast with CI
python3 scripts/task4_portfolio_optimization.py  # Efficient frontier + recommendation
python3 scripts/task5_backtest.py                # Strategy vs 60/40 benchmark backtest
```

Each script is idempotent and reads/writes to `data/processed/` and `outputs/` so you can run
them in order once, then re-run any individual one later (e.g., after tweaking a parameter)
without recomputing everything.

Run the tests with:
```bash
pytest tests/ -v
```

## Figures produced (`outputs/figures/`)

1. `01_closing_prices.png` — TSLA/BND/SPY adjusted close, 2015-2026
2. `02_daily_returns.png` — daily % change per asset
3. `03_rolling_volatility.png` — 30-day rolling annualized volatility
4. `04_tsla_outliers.png` — TSLA return outliers (|z|>3) flagged
5. `05_correlation_heatmap.png` — daily return correlation matrix
6. `06_model_comparison_test.png` — ARIMA vs LSTM-substitute on the test period
7. `07_future_forecast_ci.png` — 12-month TSLA forecast with 50%/95% confidence bands
8. `08_efficient_frontier.png` — Efficient Frontier with Max-Sharpe & Min-Vol portfolios marked
9. `09_covariance_heatmap.png` — daily return covariance matrix
10. `10_backtest_cumulative_returns.png` — strategy vs 60/40 benchmark cumulative growth

## Reports

- **Interim Report** (`reports/Interim_Report.docx`): Task 1 + partial Task 2 summary, per the
  challenge's interim submission requirements.
- **Final Investment Memo** (`reports/Final_Investment_Memo.docx`): full write-up of all five
  tasks in investment-committee memo format, with embedded figures.

## Key results from this run

See `outputs/task1_summary.json` … `task5_summary.json` for the full machine-readable numbers
referenced throughout the reports (annualized returns/volatility/Sharpe/VaR per asset, ADF test
statistics, ARIMA order and error metrics, the 12-month forecast, the recommended portfolio
weights, and the backtest performance table).
