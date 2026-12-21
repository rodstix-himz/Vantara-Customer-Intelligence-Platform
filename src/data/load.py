"""Data collection: local file -> UCI download -> synthetic fallback."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.synthetic import generate_transactions
from src.utils.config import load_config, path_for
from src.utils.logger import get_logger

log = get_logger(__name__)

RAW_COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
RENAME = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "price",
    "Customer ID": "customer_id",
    "Country": "country",
}


def _text_columns(df: pd.DataFrame) -> pd.DataFrame:
    for col in ("Invoice", "StockCode", "Description", "Country"):
        if col in df.columns:
            df[col] = df[col].astype("string").astype(object).where(df[col].notna(), None)
    return df


def _read_workbook(path: Path) -> pd.DataFrame:
    log.info("Reading %s (both sheets) - this takes a minute on the real file", path.name)
    sheets = pd.read_excel(path, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    return _text_columns(pd.concat(sheets.values(), ignore_index=True))
    # return pd.concat(sheets.values(), ignore_index=True)


def _download_uci(url: str, dest_dir: Path, filename: str) -> Path | None:
    try:
        log.info("Downloading Online Retail II from UCI (~44 MB)...")
        with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 - fixed, trusted https URL from config
            payload = resp.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            member = next(n for n in zf.namelist() if n.lower().endswith(".xlsx"))
            target = dest_dir / filename
            target.write_bytes(zf.read(member))
        return target
    except Exception as exc:  # network problems must never crash the pipeline
        log.warning("UCI download failed (%s)", exc)
        return None


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Rename to snake_case, fix dtypes and sort chronologically."""
    df = df.rename(columns=RENAME).copy()
    df["invoice"] = df["invoice"].astype(str)
    df["stock_code"] = df["stock_code"].astype(str).str.strip()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    cid = pd.to_numeric(df["customer_id"], errors="coerce")
    df["customer_id"] = cid.astype("Int64")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    return df.sort_values("invoice_date", kind="stable").reset_index(drop=True)


def load_transactions(cfg: dict[str, Any] | None = None) -> tuple[pd.DataFrame, str]:
    """Return ``(raw_standardized_df, source)`` where source is ``'real'`` or ``'synthetic'``."""
    cfg = cfg or load_config()
    raw_dir = path_for(cfg, "raw")
    interim = path_for(cfg, "interim")
    mode = cfg["data"]["source"]
    cache = interim / "raw_combined.parquet"
    scfg = cfg["data"]["synthetic"]
    synth_cache = interim / f"raw_synthetic_{scfg['n_customers']}_{scfg['seed']}.parquet"

    if mode in ("auto", "real"):
        if cache.exists():
            log.info("Using cached real data %s", cache.name)
            return standardize(pd.read_parquet(cache)), "real"
        xlsx = raw_dir / cfg["data"]["raw_filename"]
        csvs = sorted(raw_dir.glob("*.csv"))
        if not xlsx.exists() and not csvs:
            _download_uci(cfg["data"]["uci_url"], raw_dir, cfg["data"]["raw_filename"])
        if xlsx.exists():
            df = _read_workbook(xlsx)
        elif csvs:
            df = _text_columns(pd.read_csv(csvs[0], dtype={"Invoice": str, "StockCode": str}))
            # df = pd.read_csv(csvs[0], dtype={"Invoice": str, "StockCode": str})
        else:
            df = None
        if df is not None:
            missing = set(RAW_COLUMNS) - set(df.columns)
            if missing:
                raise ValueError(f"Raw file is missing columns: {sorted(missing)}")
            df[RAW_COLUMNS].to_parquet(cache, index=False)
            return standardize(df[RAW_COLUMNS]), "real"
        if mode == "real":
            raise FileNotFoundError(f"Real data not found. Download online_retail_II.xlsx from {cfg['data']['uci_url']} into {raw_dir}")
        log.warning("=" * 78)
        log.warning("REAL DATASET NOT FOUND - falling back to SYNTHETIC data that mimics its schema.")
        log.warning("Put online_retail_II.xlsx into data/raw/ and re-run for real results.")
        log.warning("=" * 78)

    if synth_cache.exists():
        return standardize(pd.read_parquet(synth_cache)), "synthetic"
    df = generate_transactions(scfg["n_customers"], scfg["seed"])
    df.to_parquet(synth_cache, index=False)
    return standardize(df), "synthetic"
