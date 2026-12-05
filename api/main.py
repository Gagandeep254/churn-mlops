"""FastAPI service exposing the churn model.

Endpoints:
    GET  /health         liveness + model status
    POST /predict        score one customer (probability, risk level, SHAP reasons)
    POST /predict-batch  score up to ``serving.max_batch_size`` customers

Run locally:
    uvicorn api.main:app --reload --port 8000     (docs at http://localhost:8000/docs)

Security (optional): set the ``API_KEY`` environment variable to require an
``X-API-Key`` header on the prediction endpoints. Unset (default) = open API,
which is convenient for local development. ``/health`` is always open.
"""

from __future__ import annotations

import os
import secrets
import time
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from api.schemas import (
    BatchRequest,
    BatchResponse,
    CustomerFeatures,
    HealthResponse,
    PredictionResponse,
)
from src import __version__
from src.config import get_logger, load_config
from src.predict import ChurnPredictor

logger = get_logger("api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model once at start-up; keep serving /health even if it fails."""
    cfg = load_config()
    app.state.config = cfg
    try:
        app.state.predictor = ChurnPredictor.load(cfg)
        logger.info("Model ready: %s", app.state.predictor.model_version)
    except Exception:  # noqa: BLE001
        logger.exception("Model could not be loaded - API starts in degraded mode")
        app.state.predictor = None
    yield


app = FastAPI(
    title="Telco Churn Prediction API",
    version=__version__,
    description="Predicts customer churn probability with SHAP-based explanations.",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Structured access log with latency."""
    start = time.perf_counter()
    response = await call_next(request)
    logger.info("%s %s -> %d (%.1f ms)", request.method, request.url.path,
                response.status_code, (time.perf_counter() - start) * 1000)  # fmt: skip
    return response


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(api_key: str | None = Security(api_key_header)) -> None:
    """Enforce the X-API-Key header only when the API_KEY env var is set."""
    expected = os.getenv("API_KEY")
    if expected and not secrets.compare_digest(api_key or "", expected):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing X-API-Key header")


def get_predictor(request: Request) -> ChurnPredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Model not loaded")
    return predictor


def _to_frame(customers: list[CustomerFeatures]) -> pd.DataFrame:
    return pd.DataFrame([c.model_dump() for c in customers])


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {"service": "churn-prediction-api", "docs": "/docs", "health": "/health"}


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    predictor: ChurnPredictor | None = getattr(request.app.state, "predictor", None)
    return HealthResponse(
        status="ok" if predictor else "degraded",
        model_loaded=predictor is not None,
        model_version=predictor.model_version if predictor else None,
        model_source=predictor.source if predictor else None,
    )


# Sync handlers: FastAPI runs them in a threadpool, so CPU-bound SHAP work
# does not block the event loop.
@app.post("/predict", response_model=PredictionResponse, dependencies=[Depends(verify_api_key)])
def predict(customer: CustomerFeatures, predictor: ChurnPredictor = Depends(get_predictor)) -> dict:
    return predictor.predict(_to_frame([customer]))[0]


@app.post("/predict-batch", response_model=BatchResponse, dependencies=[Depends(verify_api_key)])
def predict_batch(batch: BatchRequest, predictor: ChurnPredictor = Depends(get_predictor)) -> dict:
    max_size = predictor.cfg.serving.max_batch_size
    if len(batch.customers) > max_size:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"Batch limit is {max_size} customers")
    results = predictor.predict(_to_frame(batch.customers))
    counts = Counter(r["risk_level"] for r in results)
    return {
        "model_version": predictor.model_version,
        "n_customers": len(results),
        "risk_summary": {level: counts.get(level, 0) for level in ("High", "Medium", "Low")},
        "predictions": results,
    }
