"""Deep learning (TensorFlow / Keras): feed-forward ANN, LSTM on purchase sequences, anomaly autoencoder.

With only a few thousand customers these networks are *comparison / learning* models - gradient-boosted trees remain the
production recommendation (see PRD section 19). Loss curves are saved so convergence/over-fitting can be inspected.
"""

from __future__ import annotations

import os
import time
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from src.models.metrics import classification_metrics, log_run, pick_threshold
from src.utils.logger import get_logger

log = get_logger(__name__)

SPENDING_COLUMNS = [
    "frequency",
    "monetary_total",
    "monetary_avg",
    "avg_basket_size",
    "historical_clv",
    "return_rate",
    "discount_sensitivity",
    "gap_mean",
    "orders_last_90d",
]


def _keras():
    import keras
    from keras import layers

    return keras, layers


def _set_seed(seed: int) -> None:
    import keras

    keras.utils.set_random_seed(seed)


def _class_weight(y: np.ndarray) -> dict[int, float]:
    pos = max(float(y.mean()), 1e-6)
    return {0: 1.0 / (2 * (1 - pos)), 1: 1.0 / (2 * pos)}


def _fit(model, x_tr, y_tr, x_va, y_va, dcfg: dict[str, Any]):
    keras, _ = _keras()
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=dcfg["patience"], restore_best_weights=True)
    hist = model.fit(
        x_tr,
        y_tr,
        validation_data=(x_va, y_va),
        epochs=dcfg["epochs"],
        batch_size=dcfg["batch_size"],
        class_weight=_class_weight(y_tr),
        callbacks=[stop],
        verbose=0,
    )
    return {k: [float(v) for v in vals] for k, vals in hist.history.items()}


def build_ann(n_features: int, dcfg: dict[str, Any]):
    """Dense -> BatchNorm -> ReLU -> Dropout blocks with L2 regularisation and a sigmoid output."""
    keras, layers = _keras()
    reg = keras.regularizers.l2(dcfg["l2"])
    inp = keras.Input(shape=(n_features,))
    x = inp
    for units in dcfg["ann_units"]:
        x = layers.Dense(units, kernel_regularizer=reg)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(dcfg["dropout"])(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inp, out, name="churn_ann")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=[keras.metrics.AUC(name="auc")])
    return model


def build_lstm(seq_len: int, step_dim: int, dcfg: dict[str, Any]):
    keras, layers = _keras()
    inp = keras.Input(shape=(seq_len, step_dim))
    x = layers.LSTM(dcfg["lstm_units"], dropout=0.1)(inp)  # sequences are pre-padded with zeros (oldest steps first)
    x = layers.Dense(16, activation="relu")(x)
    x = layers.Dropout(dcfg["dropout"])(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inp, out, name="purchase_lstm")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=[keras.metrics.AUC(name="auc")])
    return model


def build_autoencoder(n_features: int, dcfg: dict[str, Any]):
    keras, layers = _keras()
    h1, h2 = dcfg["autoencoder_units"]
    inp = keras.Input(shape=(n_features,))
    x = layers.Dense(h1, activation="relu")(inp)
    x = layers.Dense(h2, activation="relu")(x)
    x = layers.Dense(h1, activation="relu")(x)
    out = layers.Dense(n_features)(x)
    model = keras.Model(inp, out, name="spend_autoencoder")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return model


def train_classifier(
    kind: str, x: dict[str, np.ndarray], y: dict[str, np.ndarray], cfg: dict[str, Any], log_path: Any
) -> tuple[Any, dict[str, Any], dict[str, list[float]]]:
    """Train the ANN (``kind='ann'``, 2-D input) or LSTM (``kind='lstm'``, 3-D input). Returns model, row, history."""
    dcfg, seed = cfg["deep"], cfg["project"]["seed"]
    _set_seed(seed)
    t0 = time.time()
    model = build_ann(x["train"].shape[1], dcfg) if kind == "ann" else build_lstm(x["train"].shape[1], x["train"].shape[2], dcfg)
    history = _fit(model, x["train"], y["train"], x["val"], y["val"], dcfg)
    p_val = model.predict(x["val"], verbose=0).ravel()
    thr = pick_threshold(y["val"], p_val, cfg["training"]["min_recall"])
    m = classification_metrics(y["test"], model.predict(x["test"], verbose=0).ravel(), thr)
    secs = time.time() - t0
    row = {
        "model": kind,
        "cv_roc_auc": np.nan,
        "val_roc_auc": float(classification_metrics(y["val"], p_val, thr)["roc_auc"]),
        **m,
        "train_seconds": round(secs, 1),
    }
    log_run(
        log_path,
        "churn",
        kind,
        {"epochs_run": len(history["loss"]), "units": dcfg["ann_units"] if kind == "ann" else dcfg["lstm_units"]},
        {k: v for k, v in row.items() if k not in ("model", "train_seconds")},
        secs,
    )
    log.info("%-20s test_auc=%.3f recall=%.3f f1=%.3f epochs=%d", kind, m["roc_auc"], m["recall"], m["f1"], len(history["loss"]))
    return model, row, history


def train_autoencoder(
    df: dict[str, pd.DataFrame], pre: Any, cfg: dict[str, Any], log_path: Any
) -> tuple[Any, Any, float, dict[str, list[float]], list[str]]:
    """Unsupervised anomaly detector. Returns ``(model, scaler, threshold, history, columns)``.

    The threshold is the configured percentile of reconstruction error on the training customers (assumed mostly normal).
    """
    from sklearn.preprocessing import StandardScaler

    dcfg, seed = cfg["deep"], cfg["project"]["seed"]
    _set_seed(seed)
    t0 = time.time()
    cols = SPENDING_COLUMNS

    def raw(d: pd.DataFrame) -> np.ndarray:
        return np.log1p(d[cols].astype(float).clip(lower=0))

    scaler = StandardScaler()
    x_tr = scaler.fit_transform(raw(df["train"]))  # scaler fitted on train only
    x_va = scaler.transform(raw(df["val"]))
    model = build_autoencoder(len(cols), dcfg)
    keras, _ = _keras()
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=dcfg["patience"], restore_best_weights=True)
    h = model.fit(
        x_tr, x_tr, validation_data=(x_va, x_va), epochs=dcfg["epochs"], batch_size=dcfg["batch_size"], callbacks=[stop], verbose=0
    )
    history = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    err_tr = reconstruction_error(model, scaler, df["train"], cols)
    threshold = float(np.percentile(err_tr, dcfg["anomaly_percentile"]))
    flagged = float((reconstruction_error(model, scaler, df["test"], cols) > threshold).mean())
    log_run(
        log_path,
        "anomaly",
        "autoencoder",
        {"units": dcfg["autoencoder_units"]},
        {"threshold": threshold, "test_flag_rate": flagged},
        time.time() - t0,
    )
    log.info("autoencoder: threshold=%.3f, %.1f%% of test customers flagged", threshold, 100 * flagged)
    return model, scaler, threshold, history, cols


def reconstruction_error(model: Any, scaler: Any, d: pd.DataFrame, cols: list[str]) -> np.ndarray:
    x = scaler.transform(np.log1p(d[cols].astype(float).clip(lower=0)))
    return np.mean((x - model.predict(x, verbose=0)) ** 2, axis=1)
