"""Time-ordered purchase sequences for the LSTM (amount, gap, recency of each order, dominant category)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.build import customer_purchases, make_orders
from src.utils.categories import CATEGORIES

STEP_DIM = 3 + len(CATEGORIES)


def build_sequences(tx: pd.DataFrame, as_of: pd.Timestamp | str, customer_ids: list[int] | np.ndarray, max_len: int = 12) -> np.ndarray:
    """Return array ``(n_customers, max_len, STEP_DIM)``; the most recent order is last, padding (zeros) is first.

    Only orders strictly before ``as_of`` are used (no leakage).
    """
    as_of = pd.Timestamp(as_of)
    purchases = customer_purchases(tx, as_of)
    orders = make_orders(purchases)
    dom = (
        purchases.groupby(["customer_id", "invoice", "category"], observed=True)["line_total"]
        .sum()
        .reset_index()
        .sort_values("line_total", ascending=False)
        .drop_duplicates(["customer_id", "invoice"])[["customer_id", "invoice", "category"]]
    )
    orders = orders.merge(dom, on=["customer_id", "invoice"], how="left")
    orders["gap"] = orders.groupby("customer_id")["order_date"].diff().dt.total_seconds().div(86400).fillna(0.0)
    orders["days_ago"] = (as_of - orders["order_date"]).dt.total_seconds() / 86400
    orders["rev"] = orders.groupby("customer_id").cumcount(ascending=False)
    orders = orders[orders["rev"] < max_len]

    ids = np.asarray(customer_ids)
    row_of = pd.Series(np.arange(len(ids)), index=ids)
    orders = orders[orders["customer_id"].isin(row_of.index)]
    rows = row_of.loc[orders["customer_id"]].to_numpy()
    cols = (max_len - 1 - orders["rev"]).to_numpy()
    arr = np.zeros((len(ids), max_len, STEP_DIM), dtype="float32")
    arr[rows, cols, 0] = np.log1p(orders["order_value"].clip(lower=0).to_numpy()) / 10
    arr[rows, cols, 1] = np.log1p(orders["gap"].to_numpy()) / 6
    arr[rows, cols, 2] = np.log1p(orders["days_ago"].to_numpy()) / 7
    cat_idx = orders["category"].map({c: i for i, c in enumerate(CATEGORIES)}).fillna(len(CATEGORIES) - 1).astype(int).to_numpy()
    arr[rows, cols, 3 + cat_idx] = 1.0
    return arr
