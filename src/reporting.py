"""Figures and the model report. All numbers come from the pipeline run."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25})


def plot_roc(y: np.ndarray, probas: dict[str, np.ndarray], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves - churn (test set)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(y: np.ndarray, p: np.ndarray, thr: float, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y, (p >= thr).astype(int), display_labels=["retained", "churned"], ax=ax, colorbar=False)
    ax.set_title(title)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_history(histories: dict[str, dict[str, list[float]]], path: Path) -> None:
    fig, axes = plt.subplots(1, len(histories), figsize=(5 * len(histories), 3.8), squeeze=False)
    for ax, (name, h) in zip(axes[0], histories.items(), strict=False):
        ax.plot(h["loss"], label="train loss")
        ax.plot(h["val_loss"], label="validation loss")
        ax.set(title=f"{name}: loss curve", xlabel="epoch", ylabel="loss")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_k_selection(k_table: pd.DataFrame, k: int, path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(k_table["k"], k_table["inertia"], "o-")
    ax[0].set(title="Elbow (inertia)", xlabel="k")
    ax[1].plot(k_table["k"], k_table["silhouette"], "o-", color="tab:green")
    ax[1].axvline(k, color="grey", ls="--")
    ax[1].set(title="Silhouette score (higher = better)", xlabel="k")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_segments(coords: np.ndarray, labels: pd.Series, var: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for lab in sorted(labels.unique()):
        m = (labels == lab).to_numpy()
        ax.scatter(coords[m, 0], coords[m, 1], s=9, alpha=0.6, label=lab)
    ax.set(xlabel=f"PC1 ({var[0]:.0%} var)", ylabel=f"PC2 ({var[1]:.0%} var)", title="Customer segments (PCA projection)")
    ax.legend(fontsize=7, markerscale=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_revenue(monthly: pd.Series, forecast: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(monthly.index, monthly.values, "o-", label="actual")
    ax.plot(forecast.index, forecast.values, "o--", color="tab:orange", label="forecast (seasonal naive x growth)")
    ax.set(title="Monthly net revenue", ylabel="revenue")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_anomaly(err: np.ndarray, thr: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.hist(np.clip(err, 0, np.percentile(err, 99.5)), bins=60)
    ax.axvline(thr, color="red", ls="--", label=f"threshold = {thr:.2f}")
    ax.set(title="Autoencoder reconstruction error", xlabel="MSE")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    d = df.copy()
    for c in d.select_dtypes("float").columns:
        d[c] = d[c].map(lambda v: "" if pd.isna(v) else format(v, floatfmt))
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join(["---"] * len(d.columns)) + "|"
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in d.to_numpy()]
    return "\n".join([head, sep, *rows])


def write_report(path: Path, ctx: dict[str, Any]) -> None:
    """Write ``docs/model_report.md`` from pipeline results, including the PRD success-metric check."""
    churn: pd.DataFrame = ctx["churn_results"].sort_values(["roc_auc", "recall"], ascending=False)
    best = ctx["best_churn_row"]
    clv: pd.DataFrame = ctx["clv_results"]
    best_clv = clv.loc[clv["model"] == ctx["clv_model_name"]].iloc[0]
    checks = [
        ("Churn ROC-AUC >= 0.80", best["roc_auc"], best["roc_auc"] >= 0.80),
        ("CLV R2 >= 0.60 (raw money scale)", best_clv["r2"], best_clv["r2"] >= 0.60),
        ("Churn recall >= 0.70", best["recall"], best["recall"] >= 0.70),
        ("API p95 latency < 400 ms", ctx.get("api_p95_ms", float("nan")), (ctx.get("api_p95_ms") or 1e9) < 400),
    ]
    status = (
        "SYNTHETIC demo data - these numbers only prove the code runs"
        if ctx["data_source"] == "synthetic"
        else "REAL Online Retail II data"
    )
    cols = ["model", "cv_roc_auc", "roc_auc", "recall", "precision", "f1", "accuracy", "threshold"]
    text = (
        f"""# Model report

*Generated {datetime.now():%Y-%m-%d %H:%M} - data: **{status}***

Customers: {ctx['n_customers']:,} | churn rate: {ctx['churn_rate']:.1%} | cutoff: {ctx['cutoff']} | split 70/15/15 (stratified, seed {ctx['seed']})

## Churn models (test set, threshold chosen on validation to reach recall >= {ctx['min_recall']:.0%})

{_md(churn[cols])}

**Production model:** `{ctx['churn_model_name']}` (best validation ROC-AUC among the tree ensembles). Deep models are kept as
comparison/secondary checks because ~{ctx['n_customers']:,} customers is small for neural networks.

## Customer lifetime value (next {ctx['clv_days']} days, test set)

{_md(clv[['model', 'mae', 'rmse', 'r2', 'r2_log', 'val_r2']])}

Production CLV model: `{ctx['clv_model_name']}` (best validation R2).

## Segmentation

{_md(ctx['seg_compare'])}

{_md(ctx['seg_profile'].reset_index(), '.2f')}

## Anomaly detection

Autoencoder threshold (P{ctx['anomaly_pct']} of train error): {ctx['anomaly_threshold']:.3f}; {ctx['n_anomalies']} of {ctx['n_customers']:,} customers flagged for manual review.

## Success metrics (PRD section 3.2)

| Metric | Result | Met? |
|---|---|---|
"""
        + "\n".join(f"| {n} | {v:.3f} | {'yes' if ok else 'NO - discuss'} |" for n, v, ok in checks)
        + """

Figures are in `docs/figures/`. Every run is appended to `models_artifacts/experiment_log.csv`.
"""
    )
    path.write_text(text, encoding="utf-8")
