"""
sequence_model.py
==================
"LSTM" forecaster for Task 2.

SANDBOX NOTE: TensorFlow/Keras/PyTorch cannot be installed here (no
internet access to PyPI in this environment). To keep the pipeline fully
runnable, this module uses `sklearn.neural_network.MLPRegressor` trained
on sliding windows (last WINDOW days -> next-day value) as a stand-in
"deep sequence model". It still tests the same idea the assignment asks
for (a non-linear model consuming a rolling window of lagged values),
just without a recurrent architecture.

>>> On a machine with internet access, replace `build_and_train` below
>>> with a real Keras Sequential([LSTM(50), Dense(1)]) model — the
>>> windowing / scaling / inverse-scaling code around it does not need
>>> to change. A ready-to-run Keras version is included, commented out,
>>> at the bottom of this file for that purpose.
"""
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler

WINDOW = 60


def make_windows(values, window=WINDOW):
    X, y = [], []
    for i in range(window, len(values)):
        X.append(values[i - window:i])
        y.append(values[i])
    return np.array(X), np.array(y)


def build_and_train(train_prices, window=WINDOW, seed=42):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(np.asarray(train_prices).reshape(-1, 1)).flatten()
    X_train, y_train = make_windows(scaled, window)

    model = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=800,
        early_stopping=True,
        n_iter_no_change=25,
        random_state=seed,
    )
    model.fit(X_train, y_train)
    return model, scaler


def forecast_iterative(model, scaler, history_prices, n_steps, window=WINDOW):
    """Iteratively predict n_steps ahead, feeding each prediction back in
    as done for a real LSTM multi-step forecast."""
    scaled_hist = scaler.transform(np.asarray(history_prices).reshape(-1, 1)).flatten()
    window_vals = list(scaled_hist[-window:])
    preds_scaled = []
    for _ in range(n_steps):
        x = np.array(window_vals[-window:]).reshape(1, -1)
        p = model.predict(x)[0]
        preds_scaled.append(p)
        window_vals.append(p)
    preds = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
    return preds


# ---------------------------------------------------------------------------
# Reference implementation for a real machine with TensorFlow installed.
# Not executed in this sandbox (kept here for completeness / portability).
# ---------------------------------------------------------------------------
KERAS_REFERENCE_CODE = '''
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

def build_and_train_keras(train_prices, window=60, epochs=25, batch_size=32):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(np.asarray(train_prices).reshape(-1, 1)).flatten()
    X_train, y_train = make_windows(scaled, window)
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))

    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(window, 1)),
        Dropout(0.2),
        LSTM(50),
        Dropout(0.2),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)
    return model, scaler
'''
