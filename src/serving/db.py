"""Persistence layer (SQLAlchemy). PostgreSQL in docker-compose, SQLite by default for zero-setup local use."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    inspect,
)
from sqlalchemy.engine import Engine

from src.utils.config import ROOT, load_config

metadata = MetaData()

customers = Table(
    "customers",
    metadata,
    Column("customer_id", Integer, primary_key=True, autoincrement=False),
    Column("country", String(64)),
    Column("first_order_date", DateTime),
    Column("last_order_date", DateTime),
    Column("n_orders", Integer),
    Column("total_spend", Float),
)
transactions = Table(
    "transactions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("invoice", String(32), index=True),
    Column("stock_code", String(32)),
    Column("description", Text),
    Column("quantity", Integer),
    Column("invoice_date", DateTime),
    Column("price", Float),
    Column("customer_id", Integer, ForeignKey("customers.customer_id"), index=True),
    Column("country", String(64)),
)
predictions = Table(
    "predictions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("customer_id", Integer, ForeignKey("customers.customer_id"), index=True),
    Column("scored_at", DateTime),
    Column("as_of_date", DateTime),
    Column("churn_probability", Float),
    Column("churn_flag", Boolean),
    Column("risk_band", String(16)),
    Column("predicted_clv", Float),
    Column("anomaly_score", Float),
    Column("is_anomaly", Boolean),
    Column("engagement_score", Float),
    Column("explanation", Text),
    Column("model_name", String(64)),
)
segments = Table(
    "segments",
    metadata,
    Column("customer_id", Integer, ForeignKey("customers.customer_id"), primary_key=True, autoincrement=False),
    Column("segment_id", Integer),
    Column("segment_label", String(64)),
    Column("method", String(32)),
)


def get_engine(cfg: dict[str, Any] | None = None) -> Engine:
    """Engine from the ``DATABASE_URL`` env var (or the config default). Relative sqlite paths resolve from the project root."""
    cfg = cfg or load_config()
    url = os.environ.get(cfg["db"]["url_env"]) or cfg["db"]["default_url"]
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        path = ROOT / url.replace("sqlite:///", "", 1)
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{path}"
    return create_engine(url, future=True)


def init_db(engine: Engine) -> None:
    metadata.create_all(engine)


def save_scored_customers(
    engine: Engine, cust: pd.DataFrame, preds: pd.DataFrame, segs: pd.DataFrame, tx: pd.DataFrame | None = None
) -> None:
    """Replace the customers / predictions / segments (and optionally transactions) tables with the latest run."""
    init_db(engine)
    with engine.begin() as conn:  # children first (foreign keys)
        for t in (transactions, predictions, segments, customers):
            conn.execute(delete(t))
    cust.to_sql("customers", engine, if_exists="append", index=False)
    preds.to_sql("predictions", engine, if_exists="append", index=False)
    segs.to_sql("segments", engine, if_exists="append", index=False)
    if tx is not None and len(tx):
        tx.to_sql("transactions", engine, if_exists="append", index=False, chunksize=5000)


def read_scored(engine: Engine) -> pd.DataFrame:
    """Predictions joined with segments and customer info (what the dashboard and API read)."""
    if not inspect(engine).has_table("predictions"):
        return pd.DataFrame()
    q = (
        "SELECT p.*, s.segment_id, s.segment_label, c.country, c.n_orders, c.total_spend, c.last_order_date "
        "FROM predictions p JOIN customers c ON c.customer_id = p.customer_id "
        "LEFT JOIN segments s ON s.customer_id = p.customer_id"
    )
    return pd.read_sql(q, engine)
