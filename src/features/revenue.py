"""Monthly revenue trend + a deliberately simple seasonal forecast (for the dashboard overlay)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def monthly_revenue(tx: pd.DataFrame) -> pd.Series:
    """Net product revenue per month (returns included as negatives). A trailing partial month is dropped."""
    t = tx.loc[tx["is_product"]]
    s = t.groupby(t["invoice_date"].dt.to_period("M").dt.to_timestamp())["line_total"].sum()
    if len(s) and tx["invoice_date"].max().day < 28:
        s = s.iloc[:-1]
    return s


def forecast_revenue(monthly: pd.Series, periods: int = 6) -> pd.Series:
    """Seasonal-naive forecast scaled by recent year-on-year growth (needs >= 13 months, else a flat mean)."""
    idx = pd.date_range(monthly.index[-1] + pd.offsets.MonthBegin(1), periods=periods, freq="MS")
    if len(monthly) < 13:
        return pd.Series(np.full(periods, monthly.mean()), index=idx)
    last6, prev6 = monthly.iloc[-6:].sum(), monthly.iloc[-18:-12].sum() if len(monthly) >= 18 else monthly.iloc[:6].sum()
    growth = float(np.clip(last6 / prev6, 0.6, 1.6)) if prev6 > 0 else 1.0
    vals = [monthly.iloc[-12 + (i % 12)] * growth for i in range(periods)]
    return pd.Series(vals, index=idx)
