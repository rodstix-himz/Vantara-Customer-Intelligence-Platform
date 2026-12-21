"""SHAP, LIME, partial-dependence and plain-language explanations for the production churn model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

PHRASES: dict[str, tuple[str, str]] = {
    "recency_days": ("it has been {v:.0f} days since their last order", "they ordered recently ({v:.0f} days ago)"),
    "frequency": ("they have placed only {v:.0f} order(s)", "they are a repeat buyer ({v:.0f} orders)"),
    "monetary_total": ("their total spend is low ({v:,.0f})", "their total spend is high ({v:,.0f})"),
    "monetary_avg": ("their average order value is low ({v:,.0f})", "their average order value is high ({v:,.0f})"),
    "historical_clv": ("their net historical value is low ({v:,.0f})", "their net historical value is high ({v:,.0f})"),
    "orders_last_90d": ("they made {v:.0f} order(s) in the last 90 days", "they made {v:.0f} order(s) in the last 90 days"),
    "orders_prev_90d": ("their order count in the previous 90 days was {v:.0f}", "their order count in the previous 90 days was {v:.0f}"),
    "freq_trend": ("their purchase frequency is slowing down", "their purchase frequency is speeding up"),
    "gap_mean": ("they usually wait {v:.0f} days between orders", "they usually reorder every {v:.0f} days"),
    "gap_std": ("their ordering rhythm is irregular", "their ordering rhythm is regular"),
    "tenure_days": ("they have been a customer for {v:.0f} days", "they have been a customer for {v:.0f} days"),
    "return_rate": ("they return a large share of what they buy", "they rarely return items"),
    "seasonal_concentration": ("their spending is concentrated in the Oct-Dec season", "their spending is spread across the year"),
    "avg_basket_size": ("their baskets are small", "their baskets are large"),
}


def shap_values_for(model: Any, x: pd.DataFrame) -> tuple[np.ndarray, float]:
    """SHAP values for the positive (churn) class of a tree model, plus the base value (log-odds)."""
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(x)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    base = np.atleast_1d(explainer.expected_value)
    return sv, float(base[-1])


def explain_sentence(
    customer_id: Any, proba: float, band: str, values: pd.Series, shap_row: np.ndarray, names: list[str], top_n: int = 3
) -> str:
    """Translate SHAP values into a sentence a marketing analyst can read without any ML background."""
    order = np.argsort(-np.abs(shap_row))
    reasons: list[str] = []
    for i in order:
        feat = names[i]
        if feat not in PHRASES:
            continue
        raises = shap_row[i] > 0
        tmpl = PHRASES[feat][0 if raises else 1]
        direction = "raises" if raises else "lowers"
        reasons.append(f"{tmpl.format(v=float(values[feat]))} ({direction} risk)")
        if len(reasons) == top_n:
            break
    who = f"Customer {customer_id}" if customer_id is not None else "This customer"
    head = f"{who} has a {proba:.0%} chance of churning ({band} risk)."
    return head + (" Main drivers: " + "; ".join(reasons) + "." if reasons else "")


def global_shap_plot(model: Any, x: pd.DataFrame, out_dir: Path) -> np.ndarray:
    sv, _ = shap_values_for(model, x)
    plt.figure()
    shap.summary_plot(sv, x, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png", dpi=130, bbox_inches="tight")
    plt.close("all")
    return sv


def individual_shap_plots(model: Any, x: pd.DataFrame, proba: np.ndarray, out_dir: Path) -> dict[str, int]:
    """Force plots for a low-risk, a high-risk and a borderline customer (waterfall is the fallback renderer)."""
    sv, base = shap_values_for(model, x)
    picks = {"low_risk": int(np.argmin(proba)), "high_risk": int(np.argmax(proba)), "borderline": int(np.argmin(np.abs(proba - 0.5)))}
    for name, i in picks.items():
        try:
            shap.force_plot(base, sv[i], x.iloc[i].round(1), matplotlib=True, show=False, figsize=(16, 3.4), contribution_threshold=0.08)
        except Exception:
            plt.figure()
            shap.plots.waterfall(
                shap.Explanation(values=sv[i], base_values=base, data=x.iloc[i].to_numpy(), feature_names=list(x.columns)), show=False
            )
        plt.savefig(out_dir / f"shap_force_{name}.png", dpi=120, bbox_inches="tight")
        plt.close("all")
    return picks


def lime_vs_shap(
    model: Any, x_train: pd.DataFrame, x_row: pd.DataFrame, shap_row: np.ndarray, seed: int = 42, top_n: int = 6
) -> pd.DataFrame:
    """LIME local explanation for one customer next to the SHAP ranking for the same customer."""
    from lime.lime_tabular import LimeTabularExplainer

    exp = LimeTabularExplainer(
        x_train.to_numpy(), feature_names=list(x_train.columns), class_names=["retained", "churn"], mode="classification", random_state=seed
    )
    res = exp.explain_instance(
        x_row.iloc[0].to_numpy(),
        lambda a: model.predict_proba(pd.DataFrame(a, columns=x_train.columns)),
        num_features=top_n,
        num_samples=1500,
    )
    lime_df = pd.DataFrame(res.as_list(), columns=["lime_rule", "lime_weight"])
    top_shap = pd.Series(shap_row, index=x_train.columns).sort_values(key=np.abs, ascending=False).head(top_n)
    out = pd.concat([lime_df, pd.DataFrame({"shap_feature": top_shap.index, "shap_value": top_shap.to_numpy()})], axis=1)
    return out


def partial_dependence_plots(model: Any, x: pd.DataFrame, features: list[str], out_dir: Path) -> None:
    from sklearn.inspection import PartialDependenceDisplay

    fig, ax = plt.subplots(1, len(features), figsize=(5 * len(features), 3.6))
    PartialDependenceDisplay.from_estimator(model, x, features, ax=np.atleast_1d(ax), kind="average")
    fig.suptitle("Partial dependence on predicted churn probability")
    fig.tight_layout()
    fig.savefig(out_dir / "partial_dependence.png", dpi=130)
    plt.close("all")
