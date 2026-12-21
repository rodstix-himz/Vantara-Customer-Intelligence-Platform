from __future__ import annotations

from fastapi import APIRouter, HTTPException

from api import deps
from api.schemas.models import Health

router = APIRouter(tags=["system"])


@router.get("/health", response_model=Health)
def health() -> Health:
    """Liveness + whether trained artifacts are loadable."""
    try:
        deps.get_scorer()
        return Health(status="ok", model_loaded=True)
    except HTTPException as exc:
        return Health(status="degraded", model_loaded=False, detail=str(exc.detail))


@router.get("/model/metadata")
def model_metadata() -> dict:
    """Which model is in production, its threshold and held-out test metrics."""
    s = deps.get_scorer()
    keys = [
        "trained_at",
        "data_source",
        "cutoff",
        "churn_window_days",
        "clv_horizon_days",
        "churn_model_name",
        "churn_threshold",
        "clv_model_name",
        "anomaly_threshold",
        "n_customers",
        "test_metrics",
        "segments",
    ]
    return {k: s.meta[k] for k in keys if k in s.meta}
