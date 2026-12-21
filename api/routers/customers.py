from __future__ import annotations

from fastapi import APIRouter, HTTPException

from api.schemas.models import StoredCustomer
from src.serving import db
from src.utils.config import load_config

router = APIRouter(prefix="/customers", tags=["customers"])


@router.get("/{customer_id}", response_model=StoredCustomer)
def get_customer(customer_id: int) -> StoredCustomer:
    """Latest stored batch-score for a customer (read from the database, no model call)."""
    engine = db.get_engine(load_config())
    df = db.read_scored(engine)
    if df.empty:
        raise HTTPException(503, "No scored customers in the database yet. Run: python -m src.pipeline")
    row = df.loc[df["customer_id"] == customer_id]
    if row.empty:
        raise HTTPException(404, f"Customer {customer_id} not found")
    r = row.iloc[0]
    return StoredCustomer(
        customer_id=customer_id,
        churn_probability=float(r["churn_probability"]),
        risk_band=str(r["risk_band"]),
        predicted_clv=float(r["predicted_clv"]),
        segment=r.get("segment_label"),
        country=r.get("country"),
        explanation=r.get("explanation"),
        is_anomaly=None if r.get("is_anomaly") is None else bool(r["is_anomaly"]),
    )
