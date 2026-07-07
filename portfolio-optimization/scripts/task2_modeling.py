"""
Task 2 — Build Time Series Forecasting Models (TSLA)
=====================================================
Run: python3 scripts/task2_modeling.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data_loader import load_asset_data
from src.arima_model import auto_arima_grid, fit_arima
from src.sequence_model import build_and_train, forecast_iterative, WINDOW
from src.utils import mae, rmse, mape

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(FIG_DIR, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})


def main():
    combined = load_asset_data()
    combined.index = pd.to_datetime(combined.index)
    tsla = combined["TSLA"]["Adj Close"].astype(float).interpolate().ffill().bfill()

    split_date = "2025-01-01"
    train = tsla[tsla.index < split_date]
    test = tsla[tsla.index >= split_date]
    print(f"Train: {train.index[0].date()} -> {train.index[-1].date()}  (n={len(train)})")
    print(f"Test : {test.index[0].date()} -> {test.index[-1].date()}  (n={len(test)})")

    # ------------------------------------------------------------------
    # ARIMA
    # ------------------------------------------------------------------
    best_arima = auto_arima_grid(train.values, forecast_steps=len(test),
                                  p_range=range(0, 4), d_range=(1,), q_range=range(0, 3))
    arima_forecast = best_arima["forecast"]
    arima_forecast = np.clip(arima_forecast, a_min=0.01, a_max=None)

    arima_metrics = {
        "order": best_arima["order"],
        "aic": round(best_arima["aic"], 2),
        "MAE": round(mae(test.values, arima_forecast), 3),
        "RMSE": round(rmse(test.values, arima_forecast), 3),
        "MAPE_%": round(mape(test.values, arima_forecast), 3),
    }
    print("ARIMA:", arima_metrics)

    # ------------------------------------------------------------------
    # LSTM-substitute (MLP sequence model) — see src/sequence_model.py
    # ------------------------------------------------------------------
    model, scaler = build_and_train(train.values, window=WINDOW)
    lstm_forecast = forecast_iterative(model, scaler, train.values, n_steps=len(test), window=WINDOW)

    lstm_metrics = {
        "architecture": "MLP(64,32) on 60-day windows [LSTM(50)->LSTM(50)->Dense(1) substitute]",
        "MAE": round(mae(test.values, lstm_forecast), 3),
        "RMSE": round(rmse(test.values, lstm_forecast), 3),
        "MAPE_%": round(mape(test.values, lstm_forecast), 3),
    }
    print("LSTM-substitute:", lstm_metrics)

    # ------------------------------------------------------------------
    # Comparison plot
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(train.index[-250:], train.values[-250:], label="Train (last 250d)", color="gray")
    ax.plot(test.index, test.values, label="Actual (test)", color="black", linewidth=1.8)
    ax.plot(test.index, arima_forecast, label=f"ARIMA{best_arima['order']} forecast", color="tab:orange")
    ax.plot(test.index, lstm_forecast, label="LSTM-substitute forecast", color="tab:purple")
    ax.set_title("TSLA — Test-Period Forecast: ARIMA vs LSTM-substitute")
    ax.set_ylabel("Price ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "06_model_comparison_test.png"))
    plt.close(fig)

    comparison = pd.DataFrame([
        {"Model": f"ARIMA{arima_metrics['order']}", **{k: v for k, v in arima_metrics.items() if k != 'order'}},
        {"Model": "LSTM-substitute (MLP)", **{k: v for k, v in lstm_metrics.items() if k != 'architecture'}},
    ])
    comparison.to_csv(os.path.join(OUT_DIR, "task2_model_comparison.csv"), index=False)
    print(comparison.to_string(index=False))

    results = {
        "split_date": split_date,
        "arima": arima_metrics,
        "lstm_substitute": lstm_metrics,
        "winner": "ARIMA" if arima_metrics["RMSE"] < lstm_metrics["RMSE"] else "LSTM-substitute",
    }
    with open(os.path.join(OUT_DIR, "task2_summary.json"), "w") as f:
        json.dump(results, f, indent=2)

    # persist forecasts + model artifacts for downstream tasks
    np.save(os.path.join(OUT_DIR, "arima_test_forecast.npy"), arima_forecast)
    np.save(os.path.join(OUT_DIR, "lstm_test_forecast.npy"), lstm_forecast)
    return results


if __name__ == "__main__":
    main()
