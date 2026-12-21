"""API integration tests (the fixture trains small models once)."""

import io
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.data.synthetic import generate_transactions

PAYLOAD = {
    "recency_days": 150,
    "frequency": 3,
    "monetary_total": 400.0,
    "monetary_avg": 130.0,
    "historical_clv": 390.0,
    "avg_basket_size": 35,
    "avg_unique_items": 5,
    "tenure_days": 300,
    "freq_trend": -0.3,
    "gap_mean": 80,
    "gap_std": 20,
    "orders_last_90d": 0,
    "orders_prev_90d": 1,
    "seasonal_concentration": 0.2,
    "return_rate": 0.0,
    "discount_sensitivity": 0.1,
    "country": "United Kingdom",
}


@pytest.fixture(scope="module")
def client(trained_env):
    from api import deps
    from api.main import app

    deps.reset()
    return TestClient(app)


def test_health_and_metadata(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True, "detail": None}
    meta = client.get("/model/metadata").json()
    assert meta["churn_model_name"] in {"xgboost", "lightgbm", "random_forest"} and 0 < meta["churn_threshold"] < 1


def test_single_prediction_and_explanation(client):
    r = client.post("/predict?explain=true", json={**PAYLOAD, "customer_id": 42})
    assert r.status_code == 200
    body = r.json()
    assert body["customer_id"] == 42 and 0 <= body["churn_probability"] <= 1 and body["risk_band"] in {"low", "medium", "high"}
    assert body["predicted_clv"] >= 0 and "Customer 42" in body["explanation"]
    anon = client.post("/predict?explain=true", json=PAYLOAD).json()
    assert anon["customer_id"] is None and anon["explanation"].startswith("This customer")


def test_more_recent_customer_is_less_likely_to_churn(client):
    lapsed = client.post("/predict", json={**PAYLOAD, "recency_days": 400}).json()["churn_probability"]
    active = client.post("/predict", json={**PAYLOAD, "recency_days": 5, "orders_last_90d": 3, "freq_trend": 0.4}).json()[
        "churn_probability"
    ]
    assert active < lapsed


def test_validation_errors_are_clear(client):
    bad = {**PAYLOAD, "return_rate": 3.0}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422 and "return_rate" in r.text
    missing = {k: v for k, v in PAYLOAD.items() if k != "recency_days"}
    assert client.post("/predict", json=missing).status_code == 422


def test_batch_scoring_json_and_csv(client):
    raw = generate_transactions(120, seed=11)
    buf = io.BytesIO(raw.to_csv(index=False).encode())
    r = client.post("/predict/batch?top=5", files={"file": ("tx.csv", buf, "text/csv")})
    assert r.status_code == 200 and r.json()["n_customers"] > 50 and len(r.json()["top_at_risk"]) == 5
    buf.seek(0)
    rc = client.post("/predict/batch?output=csv", files={"file": ("tx.csv", buf, "text/csv")})
    assert rc.headers["content-type"].startswith("text/csv")
    df = pd.read_csv(io.StringIO(rc.text))
    assert {"customer_id", "churn_probability", "segment_label"} <= set(df.columns)


def test_batch_rejects_bad_files(client):
    r = client.post("/predict/batch", files={"file": ("x.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")})
    assert r.status_code == 422


def test_stored_customer_lookup(client, trained_env):
    scored = pd.read_csv(trained_env["cfg"]["paths"]["processed"] + "/scored_customers.csv")
    cid = int(scored["customer_id"].iloc[0])
    r = client.get(f"/customers/{cid}")
    assert r.status_code == 200 and r.json()["customer_id"] == cid
    assert client.get("/customers/999999999").status_code == 404


def test_single_prediction_latency_p95_under_400ms(client):
    client.post("/predict", json=PAYLOAD)  # warm-up
    times = []
    for _ in range(40):
        t0 = time.perf_counter()
        assert client.post("/predict", json=PAYLOAD).status_code == 200
        times.append((time.perf_counter() - t0) * 1000)
    assert np.percentile(times, 95) < 400
