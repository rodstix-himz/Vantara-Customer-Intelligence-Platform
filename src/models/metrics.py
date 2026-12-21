"""Evaluation metrics, threshold selection and the experiment log."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def pick_threshold(y_true: np.ndarray, proba: np.ndarray, min_recall: float = 0.70) -> float:
    """Pick the decision threshold on VALIDATION data.

    Highest precision among thresholds that still reach ``min_recall`` on the churned class (recall is prioritised
    over accuracy, per the PRD). Falls back to the F1-maximising threshold if the recall target is unreachable.
    """
    grid = np.unique(np.round(proba, 4))
    best_t, best_p, best_f1_t, best_f1 = 0.5, -1.0, 0.5, -1.0
    for t in grid:
        pred = (proba >= t).astype(int)
        rec = recall_score(y_true, pred, zero_division=0)
        prec = precision_score(y_true, pred, zero_division=0)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_f1_t = f1, float(t)
        if rec >= min_recall and prec > best_p:
            best_p, best_t = prec, float(t)
    return best_t if best_p >= 0 else best_f1_t


def classification_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def regression_metrics(y_true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, pred))),
        "r2": float(r2_score(y_true, pred)),
    }


def log_run(log_path: Path, task: str, model: str, params: dict, metrics: dict, seconds: float, extra: dict | None = None) -> None:
    """Append one run to the CSV experiment log (the comparison tables are regenerated from this file)."""
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": task,
        "model": model,
        "params": json.dumps(params, default=str),
        "train_seconds": round(seconds, 2),
        **metrics,
        **(extra or {}),
    }
    new = pd.DataFrame([row])
    # Churn, CLV and anomaly runs have different metric columns, so a plain append would write values under the wrong
    # header. Merge on column names instead (the log is small, so rewriting it each time is cheap).
    if log_path.exists():
        new = pd.concat([pd.read_csv(log_path), new], ignore_index=True)
    new.to_csv(log_path, index=False)


def latest_runs(log_path: Path, task: str) -> pd.DataFrame:
    """Most recent run of each model for a task."""
    log = pd.read_csv(log_path)
    log = log[log["task"] == task].sort_values("timestamp", kind="stable")
    return log.drop_duplicates("model", keep="last").reset_index(drop=True)
