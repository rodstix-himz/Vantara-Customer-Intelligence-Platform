"""FastAPI entrypoint.  Run:  uvicorn api.main:app --reload   -> Swagger UI at http://localhost:8000/docs"""

from __future__ import annotations

import time

from fastapi import FastAPI, Request

from api.routers import customers, health, predict
from src.utils.config import load_config
from src.utils.logger import get_logger

cfg = load_config()
log = get_logger("api", cfg["logging"]["level"])

app = FastAPI(
    title="Vantara Customer Behaviour Prediction API",
    version="1.0.0",
    description="Churn probability, customer lifetime value, segment and explanation for retail customers.",
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    log.info("%s %s -> %d (%.0f ms)", request.method, request.url.path, response.status_code, (time.perf_counter() - t0) * 1000)
    return response


for r in (health.router, predict.router, customers.router):
    app.include_router(r)
