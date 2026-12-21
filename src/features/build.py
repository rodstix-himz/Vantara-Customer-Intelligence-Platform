"""Customer-level feature engineering with strict point-in-time discipline.

Every feature is computed ONLY from transactions strictly before ``as_of``. Targets are computed from the window
that starts at ``as_of`` (the cutoff). ``tests/test_features.py`` proves that changing post-cutoff data never changes
a feature value (the leakage test required by the PRD).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.utils.categories import CATEGORIES

DAY = 86400.0
AFFINITY_COLUMNS = [f"aff_{c}" for c in CATEGORIES]

# One-line justification per feature (also rendered in notebook 02).
FEATURE_DOC: dict[str, str] = {
    "recency_days": "Days since last purchase - directly precedes churn; the strongest univariate churn signal.",
    "frequency": "Number of distinct orders - separates habitual buyers from one-off purchasers.",
    "monetary_total": "Total spend - core input for churn weighting and lifetime value.",
    "monetary_avg": "Average order value - spending level per visit.",
    "historical_clv": "Net historical value (spend minus returns) - lets retention spend follow expected return.",
    "avg_basket_size": "Average units per order - top-up shopper vs bulk shopper.",
    "avg_unique_items": "Average distinct products per order - breadth of basket.",
    "tenure_days": "Days since first purchase - relationship age.",
    "freq_trend": "Slope of orders per 30-day window over the last 6 windows - captures acceleration/deceleration.",
    "gap_mean": "Mean days between consecutive orders - the customer's natural rhythm.",
    "gap_std": "Std-dev of days between orders - irregular customers are harder to predict.",
    "orders_last_90d": "Orders in the last 90 days - recent engagement.",
    "orders_prev_90d": "Orders in the 90 days before that - baseline to compare recent engagement against.",
    "seasonal_concentration": "Share of spend in Oct-Dec - gift/seasonal shopper vs year-round customer.",
    "return_rate": "Returned value / purchased value - a leading indicator of dissatisfaction.",
    "discount_sensitivity": "Share of lines bought >10% below the product's median price - promo responsiveness.",
    "engagement_score": "Composite 0-100 of recency, frequency and monetary percentile ranks (dashboard-friendly).",
    "aff_*": "Share of spend per product category - drives recommendations and next-category prediction.",
}

BASE_FEATURES: list[str] = [
    "recency_days",
    "frequency",
    "monetary_total",
    "monetary_avg",
    "historical_clv",
    "avg_basket_size",
    "avg_unique_items",
    "tenure_days",
    "freq_trend",
    "gap_mean",
    "gap_std",
    "orders_last_90d",
    "orders_prev_90d",
    "seasonal_concentration",
    "return_rate",
    "discount_sensitivity",
    *[c for c in AFFINITY_COLUMNS if c != "aff_other"],  # drop one dummy: shares sum to 1
]


def _days(td: pd.Series) -> pd.Series:
    return td.dt.total_seconds() / DAY


def customer_purchases(tx: pd.DataFrame, before: pd.Timestamp) -> pd.DataFrame:
    """Product purchase lines (no returns, no admin codes, known customer) strictly before ``before``."""
    m = tx["customer_id"].notna() & tx["is_product"] & ~tx["is_return"] & (tx["invoice_date"] < before)
    return tx.loc[m]


def make_orders(purchases: pd.DataFrame) -> pd.DataFrame:
    """Aggregate purchase lines to one row per (customer, invoice)."""
    orders = (
        purchases.groupby(["customer_id", "invoice"], observed=True)
        .agg(
            order_date=("invoice_date", "min"),
            order_value=("line_total", "sum"),
            n_items=("quantity", "sum"),
            n_unique=("stock_code", "nunique"),
        )
        .reset_index()
        .sort_values(["customer_id", "order_date"], kind="stable")
        .reset_index(drop=True)
    )
    return orders


def make_engagement_reference(feat: pd.DataFrame) -> dict[str, list[float]]:
    """Sorted reference distributions so a *single* customer can be given a comparable engagement score."""
    return {c: sorted(feat[c].astype(float).tolist()) for c in ("recency_days", "frequency", "monetary_total")}


def engagement_score(feat: pd.DataFrame, ref: dict[str, list[float]]) -> pd.Series:
    """Mean percentile rank of (inverted) recency, frequency and monetary value, scaled to 0-100."""
    parts = []
    for col, invert in (("recency_days", True), ("frequency", False), ("monetary_total", False)):
        arr = np.asarray(ref[col], dtype=float)
        pct = np.searchsorted(arr, feat[col].astype(float).to_numpy(), side="right") / len(arr)
        parts.append(1 - pct if invert else pct)
    return pd.Series(np.mean(parts, axis=0) * 100, index=feat.index).clip(0, 100)


def build_features(tx: pd.DataFrame, as_of: pd.Timestamp | str, engagement_ref: dict | None = None) -> pd.DataFrame:
    """Build one row per customer using only data strictly before ``as_of``."""
    as_of = pd.Timestamp(as_of)
    purchases = customer_purchases(tx, as_of)
    if purchases.empty:
        return pd.DataFrame(columns=["customer_id", *BASE_FEATURES, "country", "engagement_score"])
    orders = make_orders(purchases)
    orders["days_ago"] = _days(as_of - orders["order_date"])
    orders["gap"] = _days(orders.groupby("customer_id")["order_date"].diff())
    g = orders.groupby("customer_id")

    feat = pd.DataFrame(
        {
            "recency_days": g["days_ago"].min(),
            "frequency": g.size().astype(float),
            "monetary_total": g["order_value"].sum(),
            "monetary_avg": g["order_value"].mean(),
            "avg_basket_size": g["n_items"].mean(),
            "avg_unique_items": g["n_unique"].mean(),
            "tenure_days": g["days_ago"].max(),
            "gap_mean": g["gap"].mean(),
            "gap_std": g["gap"].std(ddof=0),
        }
    )
    feat["gap_mean"] = feat["gap_mean"].fillna(feat["tenure_days"])  # single-order customers
    feat["gap_std"] = feat["gap_std"].fillna(0.0)

    feat["orders_last_90d"] = orders.assign(f=orders["days_ago"] < 90).groupby("customer_id")["f"].sum().astype(float)
    feat["orders_prev_90d"] = (
        orders.assign(f=(orders["days_ago"] >= 90) & (orders["days_ago"] < 180)).groupby("customer_id")["f"].sum().astype(float)
    )

    # purchase-frequency trend: least-squares slope of orders per 30-day window (6 windows, oldest -> newest)
    win = (orders["days_ago"] // 30).astype(int)
    counts = pd.crosstab(orders["customer_id"], win).reindex(columns=range(6), fill_value=0)
    x = 2.5 - np.arange(6)  # window 0 (newest) -> +2.5, window 5 (oldest) -> -2.5
    feat["freq_trend"] = (counts.to_numpy() * x).sum(axis=1) / (x**2).sum()
    feat["freq_trend"] = pd.Series(feat["freq_trend"].to_numpy(), index=counts.index).reindex(feat.index).fillna(0.0)

    q4 = orders.assign(v=np.where(orders["order_date"].dt.month >= 10, orders["order_value"], 0.0)).groupby("customer_id")["v"].sum()
    feat["seasonal_concentration"] = (q4 / feat["monetary_total"].replace(0, np.nan)).fillna(0.0)

    rets = tx.loc[tx["customer_id"].notna() & tx["is_product"] & tx["is_return"] & (tx["invoice_date"] < as_of)]
    ret_value = rets.assign(v=rets["line_total"].abs()).groupby("customer_id")["v"].sum().reindex(feat.index).fillna(0.0)
    feat["return_rate"] = (ret_value / feat["monetary_total"].replace(0, np.nan)).fillna(0.0).clip(0, 1)
    feat["historical_clv"] = feat["monetary_total"] - ret_value

    med_price = purchases.groupby("stock_code")["price"].median()
    cheap = purchases["price"] < 0.9 * purchases["stock_code"].map(med_price)
    feat["discount_sensitivity"] = cheap.groupby(purchases["customer_id"]).mean().reindex(feat.index).fillna(0.0)

    spend = purchases.groupby(["customer_id", "category"])["line_total"].sum().unstack(fill_value=0.0)
    spend = spend.reindex(columns=CATEGORIES, fill_value=0.0).reindex(feat.index).fillna(0.0)
    share = spend.div(spend.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    for c in CATEGORIES:
        feat[f"aff_{c}"] = share[c]

    feat["country"] = purchases.sort_values("invoice_date").groupby("customer_id")["country"].last().reindex(feat.index)

    ref = engagement_ref or make_engagement_reference(feat)
    feat["engagement_score"] = engagement_score(feat, ref)
    feat = feat.reset_index().rename(columns={"index": "customer_id"})
    feat["customer_id"] = feat["customer_id"].astype("int64")
    return feat


def build_targets(
    tx: pd.DataFrame, cutoff: pd.Timestamp | str, churn_days: int, clv_days: int, customer_ids: pd.Series | list[int]
) -> pd.DataFrame:
    """Targets from the window AFTER the cutoff for the given customers.

    ``churn`` = 1 if the customer made no purchase in the ``churn_days`` after the cutoff;
    ``clv_future`` = net spend (purchases minus returns, floored at 0) in the ``clv_days`` after the cutoff.
    """
    cutoff = pd.Timestamp(cutoff)
    base = tx["customer_id"].notna() & tx["is_product"] & (tx["invoice_date"] >= cutoff)
    clv_win = tx.loc[base & (tx["invoice_date"] < cutoff + pd.Timedelta(days=clv_days))]
    churn_win = tx.loc[base & ~tx["is_return"] & (tx["invoice_date"] < cutoff + pd.Timedelta(days=churn_days))]
    ids = pd.Series(list(customer_ids), dtype="int64", name="customer_id")
    clv = clv_win.groupby("customer_id")["line_total"].sum().clip(lower=0)
    clv.index = clv.index.astype("int64")
    bought = set(churn_win["customer_id"].dropna().astype("int64"))
    out = ids.to_frame()
    out["clv_future"] = out["customer_id"].map(clv).fillna(0.0)
    out["churn"] = (~out["customer_id"].isin(bought)).astype(int)
    return out


def build_dataset(tx: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Features (before cutoff) + targets (after cutoff) for every customer seen before the cutoff."""
    f = cfg["features"]
    cutoff = pd.Timestamp(f["cutoff_date"])
    feats = build_features(tx, cutoff)
    targets = build_targets(tx, cutoff, f["churn_window_days"], f["clv_horizon_days"], feats["customer_id"])
    return feats.merge(targets, on="customer_id", how="left")
