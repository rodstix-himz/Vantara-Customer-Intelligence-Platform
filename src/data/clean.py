"""Data cleaning. Pure, unit-testable functions shared by the training pipeline and the live API."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from src.utils.categories import categorize_series
from src.utils.logger import get_logger

log = get_logger(__name__)

_PRODUCT_CODE = re.compile(r"^\d{5}[A-Za-z]{0,2}$")


def is_product_code(code: str) -> bool:
    """Real products have 5 digits (+ optional letters). POST, M, BANK CHARGES, DOT, ... are administrative."""
    return bool(_PRODUCT_CODE.match(str(code).strip()))


def standardize_descriptions(df: pd.DataFrame) -> pd.DataFrame:
    """Upper-case/trim descriptions and replace each with the most frequent one for its StockCode."""
    out = df.copy()
    out["description"] = out["description"].astype("string").str.strip().str.upper().str.replace(r"\s+", " ", regex=True)
    known = out.dropna(subset=["description"])
    lookup = (
        known.groupby(["stock_code", "description"])
        .size()
        .reset_index(name="n")
        .sort_values(["stock_code", "n"], ascending=[True, False])
        .drop_duplicates("stock_code")
        .set_index("stock_code")["description"]
    )
    out["description"] = out["stock_code"].map(lookup).fillna(out["description"])
    return out


def clean_transactions(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Clean the standardized transaction table.

    Rules (each logged): drop exact duplicate lines; keep returns (negative quantity / 'C' invoices) and flag
    them; drop zero/negative prices (adjustments); drop absurd data-entry errors; flag - not drop - statistical
    outliers; flag administrative stock codes; normalise descriptions; derive ``line_total`` and ``category``.
    Rows with a missing customer id are KEPT (needed for product-level analysis); customer-level code filters them.
    """
    ccfg = cfg["cleaning"]
    n0 = len(df)
    out = df.drop_duplicates().copy()
    log.info("Dropped %d exact duplicate lines", n0 - len(out))

    out["is_return"] = out["invoice"].str.upper().str.startswith("C") | (out["quantity"] < 0)

    n = len(out)
    out = out[out["price"] > 0]
    log.info("Dropped %d rows with price <= 0 (adjustments / manual corrections)", n - len(out))

    n = len(out)
    out = out[(out["quantity"].abs() < ccfg["max_abs_quantity"]) & (out["price"] <= ccfg["max_price"])]
    log.info("Dropped %d data-entry-error rows (|qty| >= %s or price > %s)", n - len(out), ccfg["max_abs_quantity"], ccfg["max_price"])

    out["is_product"] = out["stock_code"].map(is_product_code)
    out = standardize_descriptions(out)

    # IQR fences on the log scale for POSITIVE quantities / prices: flagged, never dropped (bulk orders are legitimate)
    k = ccfg["iqr_multiplier"]
    for col in ("quantity", "price"):
        s = np.log1p(out.loc[~out["is_return"] & out["is_product"], col].abs())
        q1, q3 = s.quantile([0.25, 0.75])
        hi = q3 + k * (q3 - q1)
        out[f"{col}_outlier"] = np.log1p(out[col].abs()) > hi
    out["is_bulk_line"] = out["quantity_outlier"] & ~out["is_return"]

    out["line_total"] = out["quantity"] * out["price"]
    out["category"] = categorize_series(out["description"])
    out = out.sort_values("invoice_date", kind="stable").reset_index(drop=True)
    log.info("Clean table: %d rows, %d with customer id", len(out), int(out["customer_id"].notna().sum()))
    return out
