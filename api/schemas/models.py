"""Pydantic request / response models (clear validation errors for malformed customer records)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    """Customer-level features, computed from transactions strictly before the scoring date."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "recency_days": 120,
                "frequency": 4,
                "monetary_total": 650.0,
                "monetary_avg": 160.0,
                "historical_clv": 630.0,
                "avg_basket_size": 40,
                "avg_unique_items": 6,
                "tenure_days": 400,
                "freq_trend": -0.2,
                "gap_mean": 90,
                "gap_std": 25,
                "orders_last_90d": 0,
                "orders_prev_90d": 1,
                "seasonal_concentration": 0.3,
                "return_rate": 0.02,
                "discount_sensitivity": 0.1,
                "aff_christmas": 0.1,
                "aff_lighting": 0.15,
                "aff_bags": 0.15,
                "aff_kitchen": 0.15,
                "aff_stationery_gifts": 0.2,
                "aff_home_decor": 0.15,
                "country": "United Kingdom",
            }
        }
    )

    customer_id: int | None = Field(None, description="Optional id echoed back in the response")
    recency_days: float = Field(..., ge=0, description="Days since the last purchase")
    frequency: float = Field(..., ge=1, description="Number of distinct orders")
    monetary_total: float = Field(..., ge=0)
    monetary_avg: float = Field(..., ge=0)
    historical_clv: float = Field(..., description="Net spend (purchases minus returns)")
    avg_basket_size: float = Field(..., ge=0)
    avg_unique_items: float = Field(..., ge=0)
    tenure_days: float = Field(..., ge=0)
    freq_trend: float
    gap_mean: float = Field(..., ge=0)
    gap_std: float = Field(..., ge=0)
    orders_last_90d: float = Field(..., ge=0)
    orders_prev_90d: float = Field(..., ge=0)
    seasonal_concentration: float = Field(..., ge=0, le=1)
    return_rate: float = Field(..., ge=0, le=1)
    discount_sensitivity: float = Field(..., ge=0, le=1)
    aff_christmas: float = Field(0, ge=0, le=1)
    aff_lighting: float = Field(0, ge=0, le=1)
    aff_bags: float = Field(0, ge=0, le=1)
    aff_kitchen: float = Field(0, ge=0, le=1)
    aff_stationery_gifts: float = Field(0, ge=0, le=1)
    aff_home_decor: float = Field(0, ge=0, le=1)
    country: str = Field("United Kingdom", min_length=2)


class Prediction(BaseModel):
    customer_id: int | None = None
    churn_probability: float
    churn_flag: bool
    risk_band: str
    predicted_clv: float
    segment: str
    engagement_score: float
    explanation: str | None = None
    model_name: str


class BatchResult(BaseModel):
    n_customers: int
    n_high_risk: int
    n_flagged: int
    top_at_risk: list[Prediction]


class StoredCustomer(BaseModel):
    customer_id: int
    churn_probability: float
    risk_band: str
    predicted_clv: float
    segment: str | None
    country: str | None
    explanation: str | None
    is_anomaly: bool | None


class Health(BaseModel):
    status: str
    model_loaded: bool
    detail: str | None = None
