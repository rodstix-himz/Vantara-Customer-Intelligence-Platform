"""Shared fixtures. ``trained_env`` runs the whole pipeline once (small synthetic data) into a temp directory."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import FAST_OVERRIDES, load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg() -> dict:
    return load_config()


@pytest.fixture(scope="session")
def tiny_tx() -> pd.DataFrame:
    """Hand-made, already-clean transaction table with known answers."""
    rows = [
        # invoice, stock, desc, qty, date, price, customer, country, return
        ("1", "10001", "RED MUG", 2, "2011-01-10", 5.0, 1, "United Kingdom", False),
        ("2", "10002", "BLUE BAG", 1, "2011-03-01", 20.0, 1, "United Kingdom", False),
        ("3", "10001", "RED MUG", 4, "2011-05-20", 5.0, 1, "United Kingdom", False),
        ("C4", "10001", "RED MUG", -1, "2011-05-25", 5.0, 1, "United Kingdom", True),
        ("5", "10003", "CANDLE", 3, "2011-02-01", 10.0, 2, "Germany", False),
        # AFTER the cutoff (2011-06-01): must never influence features
        ("6", "10001", "RED MUG", 100, "2011-06-15", 5.0, 1, "United Kingdom", False),
        ("7", "10002", "BLUE BAG", 5, "2011-07-01", 20.0, 3, "France", False),
        ("8", "POST", "POSTAGE", 1, "2011-03-01", 18.0, 1, "United Kingdom", False),
    ]
    df = pd.DataFrame(
        rows, columns=["invoice", "stock_code", "description", "quantity", "invoice_date", "price", "customer_id", "country", "is_return"]
    )
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["customer_id"] = df["customer_id"].astype("Int64")
    df["line_total"] = df["quantity"] * df["price"]
    df["is_product"] = df["stock_code"] != "POST"
    from src.utils.categories import categorize_series

    df["category"] = categorize_series(df["description"])
    return df


@pytest.fixture(scope="session")
def trained_env(tmp_path_factory: pytest.TempPathFactory):
    """Run the full pipeline on small synthetic data in an isolated folder and point the app at it."""
    import os

    from src.pipeline import run

    root = tmp_path_factory.mktemp("vantara")
    overrides = {
        **FAST_OVERRIDES,
        "data": {"source": "synthetic", "synthetic": {"n_customers": 700, "seed": 3}},
        "paths": {k: str(root / k) for k in ("raw", "interim", "processed", "artifacts", "figures", "docs")},
        "db": {"default_url": f"sqlite:///{root / 'test.db'}"},
    }
    cfg_path = root / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(load_config(overrides=overrides)))
    old = os.environ.get("VANTARA_CONFIG")
    os.environ["VANTARA_CONFIG"] = str(cfg_path)
    os.environ.pop("DATABASE_URL", None)
    summary = run(load_config(cfg_path))
    yield {"root": root, "cfg": load_config(cfg_path), "summary": summary}
    if old is None:
        os.environ.pop("VANTARA_CONFIG", None)
    else:
        os.environ["VANTARA_CONFIG"] = old
