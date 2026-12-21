"""Data validation checks. Raises on failure so bad data never reaches feature engineering."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils.logger import get_logger

log = get_logger(__name__)

REQUIRED = ["invoice", "stock_code", "description", "quantity", "invoice_date", "price", "customer_id", "country"]


class DataValidationError(ValueError):
    """Raised when a validation rule is violated."""


def validate_transactions(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run schema, null-rate, date-range and size checks. Returns a small report dict, raises on failure."""
    vcfg = cfg["validation"]
    problems: list[str] = []

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise DataValidationError(f"Schema check failed, missing columns: {missing}")
    if len(df) < vcfg["min_rows"]:
        problems.append(f"only {len(df)} rows (< {vcfg['min_rows']})")

    null_cid = float(df["customer_id"].isna().mean())
    if null_cid > vcfg["max_null_customer_id"]:
        problems.append(f"customer_id null rate {null_cid:.1%} > {vcfg['max_null_customer_id']:.0%}")
    for col in ("invoice", "stock_code", "invoice_date", "quantity", "price"):
        rate = float(df[col].isna().mean())
        if rate > 0.01:
            problems.append(f"column '{col}' null rate {rate:.1%} > 1%")

    lo, hi = df["invoice_date"].min(), df["invoice_date"].max()
    if lo < pd.Timestamp(vcfg["min_date"]) or hi > pd.Timestamp(vcfg["max_date"]):
        problems.append(f"dates {lo.date()}..{hi.date()} outside [{vcfg['min_date']}, {vcfg['max_date']}]")

    report = {"rows": int(len(df)), "customer_id_null_rate": null_cid, "date_min": str(lo), "date_max": str(hi)}
    if problems:
        for p in problems:
            log.error("VALIDATION FAILED: %s", p)
        raise DataValidationError("; ".join(problems))
    log.info("Validation passed: %s", report)
    return report
