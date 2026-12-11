"""
predictor.py — Stock price prediction & evaluation engine.

Uses the pre-trained stacked LSTM model (keras_model.h5, 100-day lookback) when
TensorFlow is available, with a pure-NumPy Ridge Autoregressive fallback if
TensorFlow is not installed in the active environment.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd

LOOKBACK = 100
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keras_model.h5")


def has_tensorflow() -> bool:
    """Return True if TensorFlow is importable in the current Python environment."""
    try:
        import tensorflow  # noqa: F401
        return True
    except Exception:
        return False


def load_lstm_model(model_path: str = DEFAULT_MODEL_PATH):
    """Load the saved Keras LSTM model with compile=False for inference."""
    if not os.path.exists(model_path):
        return None
    import tensorflow as tf
    return tf.keras.models.load_model(model_path, compile=False)


def _fit_minmax(values: np.ndarray) -> tuple[float, float]:
    d_min = float(np.min(values))
    d_max = float(np.max(values))
    span = max(d_max - d_min, 1e-9)
    return d_min, span


def _make_sequences(scaled: np.ndarray, lookback: int) -> np.ndarray:
    windows = [scaled[i - lookback : i] for i in range(lookback, len(scaled))]
    return np.asarray(windows, dtype=np.float32)


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Compute regression and directional accuracy metrics on test predictions."""
    actual = np.asarray(actual, dtype=np.float64).ravel()
    predicted = np.asarray(predicted, dtype=np.float64).ravel()

    err = actual - predicted
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    denom = np.where(np.abs(actual) < 1e-9, 1e-9, np.abs(actual))
    mape = float(np.mean(np.abs(err) / denom) * 100.0)

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    if len(actual) >= 2:
        actual_dir = np.sign(actual[1:] - actual[:-1])
        pred_dir = np.sign(predicted[1:] - actual[:-1])
        dir_acc = float(np.mean(actual_dir == pred_dir) * 100.0)
    else:
        dir_acc = 0.0

    return {
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "r2": r2,
        "directional_accuracy": dir_acc,
    }


def _ridge_fit_predict(
    train_scaled: np.ndarray,
    test_window_scaled: np.ndarray,
    full_scaled: np.ndarray,
    horizon: int,
    lag: int = 20,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Ridge Autoregressive fallback trained on lagged returns/levels."""
    X_tr = _make_sequences(train_scaled, lag)
    y_tr = train_scaled[lag:]
    # Add bias term
    X_b = np.hstack([X_tr, np.ones((len(X_tr), 1), dtype=np.float32)])
    reg = alpha * np.eye(X_b.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    w = np.linalg.solve(X_b.T @ X_b + reg, X_b.T @ y_tr)

    # Test evaluation using last `lag` training points prepended to test
    X_te = _make_sequences(test_window_scaled, lag)
    X_te_b = np.hstack([X_te, np.ones((len(X_te), 1), dtype=np.float32)])
    test_pred_scaled = (X_te_b @ w).ravel()

    # Iterative future forecast
    buf = list(full_scaled[-lag:].astype(np.float64))
    fut_scaled = []
    for _ in range(horizon):
        feat = np.asarray(buf[-lag:] + [1.0], dtype=np.float64)
        nxt = float(feat @ w)
        fut_scaled.append(nxt)
        buf.append(nxt)

    return test_pred_scaled, np.asarray(fut_scaled, dtype=np.float64)


def run_price_prediction(
    df: pd.DataFrame,
    horizon: int = 7,
    model: Any = None,
    model_path: str = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """
    Evaluate model accuracy on the 30% holdout test split (with strict train-only
    MinMax scaling to prevent data leakage) and forecast `horizon` trading days ahead.
    """
    if df is None or df.empty or "Close" not in df.columns:
        raise ValueError("Historical Close price data is required for prediction.")

    close_series = df["Close"].squeeze().dropna()
    n = len(close_series)
    min_required = LOOKBACK + 40
    if n < min_required:
        raise ValueError(
            f"Need at least {min_required} trading days for 100-day lookback prediction "
            f"(got {n}). Extend the Start Date in the sidebar."
        )

    values = close_series.to_numpy(dtype=np.float64)
    dates = close_series.index

    split_idx = int(n * 0.70)
    if split_idx <= LOOKBACK + 5:
        split_idx = LOOKBACK + 5

    train_vals = values[:split_idx]
    test_vals = values[split_idx:]
    test_dates = dates[split_idx:]

    # Fit scaler strictly on training split for unbiased test evaluation
    tr_min, tr_span = _fit_minmax(train_vals)
    past_100 = train_vals[-LOOKBACK:]
    eval_series = np.concatenate([past_100, test_vals])
    eval_scaled = (eval_series - tr_min) / tr_span

    # Fit scaler on full series for out-of-sample future forecasting
    full_min, full_span = _fit_minmax(values)
    full_scaled = (values - full_min) / full_span

    active_model = model
    if active_model is None and has_tensorflow() and os.path.exists(model_path):
        active_model = load_lstm_model(model_path)

    if active_model is not None:
        engine = "LSTM Deep Learning (keras_model.h5)"
        X_test = _make_sequences(eval_scaled, LOOKBACK).reshape(-1, LOOKBACK, 1)
        pred_test_scaled = active_model.predict(X_test, verbose=0).reshape(-1)
        test_pred = pred_test_scaled * tr_span + tr_min

        # Iterative multi-day future forecast
        window = list(full_scaled[-LOOKBACK:])
        fut_scaled = []
        for _ in range(horizon):
            x_in = np.asarray(window[-LOOKBACK:], dtype=np.float32).reshape(1, LOOKBACK, 1)
            nxt = float(active_model.predict(x_in, verbose=0).reshape(-1)[0])
            fut_scaled.append(nxt)
            window.append(nxt)
        future_pred = np.asarray(fut_scaled, dtype=np.float64) * full_span + full_min
    else:
        engine = "Ridge Autoregressive (Fallback — TensorFlow unavailable)"
        lag = min(20, len(train_vals) - 2)
        tr_scaled = (train_vals - tr_min) / tr_span
        ridge_eval = (np.concatenate([train_vals[-lag:], test_vals]) - tr_min) / tr_span
        pred_test_scaled, fut_scaled = _ridge_fit_predict(
            tr_scaled, ridge_eval, full_scaled, horizon=horizon, lag=lag
        )
        test_pred = pred_test_scaled * tr_span + tr_min
        future_pred = fut_scaled * full_span + full_min

    metrics = compute_metrics(test_vals, test_pred)

    last_date = pd.Timestamp(dates[-1])
    if last_date.tzinfo is not None:
        last_date = last_date.tz_localize(None)
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon)

    last_actual = float(values[-1])
    next_day_pred = float(future_pred[0])
    horizon_end_pred = float(future_pred[-1])
    expected_change_pct = ((horizon_end_pred - last_actual) / last_actual * 100.0) if last_actual else 0.0

    return {
        "engine": engine,
        "train_size": len(train_vals),
        "test_size": len(test_vals),
        "test_dates": test_dates,
        "test_actual": test_vals,
        "test_predicted": test_pred,
        "metrics": metrics,
        "future_dates": future_dates,
        "future_predicted": future_pred,
        "last_actual": last_actual,
        "next_day_pred": next_day_pred,
        "horizon_end_pred": horizon_end_pred,
        "expected_change_pct": expected_change_pct,
    }
