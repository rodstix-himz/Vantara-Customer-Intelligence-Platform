from __future__ import annotations

import io

import pandas as pd
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse

from api import deps
from api.schemas.models import BatchResult, CustomerFeatures, Prediction

router = APIRouter(tags=["prediction"])


def _to_prediction(row: pd.Series) -> Prediction:
    return Prediction(
        customer_id=int(row["customer_id"]),
        churn_probability=float(row["churn_probability"]),
        churn_flag=bool(row["churn_flag"]),
        risk_band=str(row["risk_band"]),
        predicted_clv=float(row["predicted_clv"]),
        segment=str(row["segment_label"]),
        engagement_score=float(row["engagement_score"]),
        explanation=row.get("explanation"),
        model_name=str(row["model_name"]),
    )


@router.post("/predict", response_model=Prediction)
def predict(
    payload: CustomerFeatures, explain: bool = Query(False, description="Include the plain-language SHAP explanation")
) -> Prediction:
    """Score ONE customer from engineered features."""
    scorer = deps.get_scorer()
    data = payload.model_dump(exclude_none=True)
    row = pd.DataFrame([data])
    scored = scorer.score_features(row, explain=explain)
    pred = _to_prediction(scored.iloc[0])
    pred.customer_id = payload.customer_id
    return pred


@router.post("/predict/batch")
async def predict_batch(
    file: UploadFile = File(..., description="CSV or XLSX of raw transactions (Online Retail II columns)"),
    output: str = Query("json", pattern="^(json|csv)$"),
    top: int = Query(20, ge=1, le=500),
):
    """Batch-score every customer found in an uploaded transaction file."""
    scorer = deps.get_scorer()
    content = await file.read()
    try:
        raw = (
            pd.read_excel(io.BytesIO(content))
            if (file.filename or "").lower().endswith(("xlsx", "xls"))
            else pd.read_csv(io.BytesIO(content))
        )
        scored, _ = scorer.score_transactions(raw, explain=output == "json")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if output == "csv":
        buf = io.StringIO()
        scored.drop(columns=["explanation"], errors="ignore").to_csv(buf, index=False)
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=scored_customers.csv"}
        )
    ranked = scored.assign(_k=scored["churn_probability"] * scored["predicted_clv"]).sort_values("_k", ascending=False)
    return BatchResult(
        n_customers=len(scored),
        n_high_risk=int((scored["risk_band"] == "high").sum()),
        n_flagged=int(scored["churn_flag"].sum()),
        top_at_risk=[_to_prediction(r) for _, r in ranked.head(top).iterrows()],
    )
