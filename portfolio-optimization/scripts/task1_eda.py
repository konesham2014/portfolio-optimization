"""
Task 1 — Preprocess and Explore the Data
=========================================
Run: python3 scripts/task1_eda.py
Outputs figures to outputs/figures/ and a JSON summary to outputs/task1_summary.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data_loader import load_asset_data, TICKERS
from src.utils import adf_test, annualize_return, annualize_vol, sharpe_ratio, historical_var

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})


def main():
    combined = load_asset_data()
    combined.index = pd.to_datetime(combined.index)

    summary = {"data_shape": list(combined.shape), "assets": TICKERS}

    # ---- 1. Basic stats & dtypes & missing values -------------------------
    closes, returns = {}, {}
    missing_report = {}
    for t in TICKERS:
        s = combined[t]["Adj Close"].astype(float)
        n_missing = int(s.isna().sum())
        missing_report[t] = n_missing
        s = s.interpolate(method="linear").ffill().bfill()  # handle gaps
        closes[t] = s
        returns[t] = s.pct_change().dropna()

    summary["missing_values_before_cleaning"] = missing_report
    summary["basic_stats"] = {
        t: closes[t].describe().to_dict() for t in TICKERS
    }

    close_df = pd.DataFrame(closes)
    ret_df = pd.DataFrame(returns)
    close_df.to_csv(os.path.join(OUT_DIR, "..", "data", "processed", "clean_close_prices.csv"))
    ret_df.to_csv(os.path.join(OUT_DIR, "..", "data", "processed", "daily_returns.csv"))

    # ---- 2. Closing price over time ---------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    for ax, t in zip(axes, TICKERS):
        ax.plot(close_df.index, close_df[t], color={"TSLA": "tab:red", "BND": "tab:green",
                                                       "SPY": "tab:blue"}[t])
        ax.set_title(f"{t} — Adjusted Close Price (2015-2026)")
        ax.set_ylabel("Price ($)")
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "01_closing_prices.png"))
    plt.close(fig)

    # ---- 3. Daily % change (volatility view) -------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    for ax, t in zip(axes, TICKERS):
        ax.plot(ret_df.index, ret_df[t] * 100, linewidth=0.6,
                 color={"TSLA": "tab:red", "BND": "tab:green", "SPY": "tab:blue"}[t])
        ax.set_title(f"{t} — Daily % Change")
        ax.set_ylabel("Return (%)")
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "02_daily_returns.png"))
    plt.close(fig)

    # ---- 4. Rolling mean/std (volatility clustering) -----------------------
    window = 30
    fig, ax = plt.subplots(figsize=(11, 5))
    for t, c in zip(TICKERS, ["tab:red", "tab:green", "tab:blue"]):
        roll_std = ret_df[t].rolling(window).std() * np.sqrt(252) * 100
        ax.plot(roll_std.index, roll_std, label=f"{t} {window}D annualized vol (%)", color=c)
    ax.set_title(f"Rolling {window}-Day Annualized Volatility")
    ax.set_ylabel("Annualized Volatility (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "03_rolling_volatility.png"))
    plt.close(fig)

    # ---- 5. Outlier detection (z-score on returns) -------------------------
    outliers = {}
    for t in TICKERS:
        z = (ret_df[t] - ret_df[t].mean()) / ret_df[t].std()
        out = ret_df[t][np.abs(z) > 3]
        outliers[t] = {
            "n_outliers": int(len(out)),
            "top5_abs_return_dates": [str(d.date()) for d in out.abs().sort_values(ascending=False).head(5).index],
        }
    summary["outliers_3sigma"] = outliers

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(ret_df.index, ret_df["TSLA"] * 100, color="tab:red", linewidth=0.6, label="TSLA daily return")
    z = (ret_df["TSLA"] - ret_df["TSLA"].mean()) / ret_df["TSLA"].std()
    out_idx = ret_df["TSLA"][np.abs(z) > 3].index
    ax.scatter(out_idx, ret_df["TSLA"].loc[out_idx] * 100, color="black", zorder=5, s=25, label="Outliers (|z|>3)")
    ax.set_title("TSLA Daily Returns with Outliers Flagged")
    ax.set_ylabel("Return (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "04_tsla_outliers.png"))
    plt.close(fig)

    # ---- 6. Stationarity: ADF on prices vs returns -------------------------
    adf_results = {}
    for t in TICKERS:
        adf_results[f"{t}_price"] = adf_test(close_df[t], f"{t} price")
        adf_results[f"{t}_return"] = adf_test(ret_df[t], f"{t} return")
    summary["adf_tests"] = adf_results

    # ---- 7. Risk metrics: VaR & Sharpe --------------------------------------
    risk = {}
    for t in TICKERS:
        r = ret_df[t]
        risk[t] = {
            "annualized_return_%": round(annualize_return(r) * 100, 2),
            "annualized_vol_%": round(annualize_vol(r) * 100, 2),
            "sharpe_ratio": round(sharpe_ratio(r), 3),
            "VaR_95%_daily_%": round(historical_var(r, 0.05) * 100, 2),
            "VaR_99%_daily_%": round(historical_var(r, 0.01) * 100, 2),
        }
    summary["risk_metrics"] = risk

    # Correlation heatmap (bonus insight, used later for MPT sanity check)
    fig, ax = plt.subplots(figsize=(5, 4))
    corr = ret_df.corr()
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(3)); ax.set_xticklabels(TICKERS)
    ax.set_yticks(range(3)); ax.set_yticklabels(TICKERS)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    ax.set_title("Daily Return Correlation")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "05_correlation_heatmap.png"))
    plt.close(fig)

    with open(os.path.join(OUT_DIR, "task1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("Task 1 complete.")
    print(json.dumps(summary["risk_metrics"], indent=2))
    print("ADF (return series) stationary at 5%:",
          {t: adf_results[f"{t}_return"]["stationary_at_5%"] for t in TICKERS})
    print("ADF (price series) stationary at 5%:",
          {t: adf_results[f"{t}_price"]["stationary_at_5%"] for t in TICKERS})


if __name__ == "__main__":
    main()
