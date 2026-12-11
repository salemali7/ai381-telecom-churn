"""FastAPI application entry point for Telecom Customer Churn Prediction."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from app.config import Settings, settings
from app.model_loader import ModelService, classify_risk_tier, identify_risk_factors
from app.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerFeatures,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from app.ui import DASHBOARD_HTML

logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

REQUEST_COUNT = Counter(
    "churn_api_requests_total",
    "Total HTTP requests handled by the Telecom Churn API",
    ["method", "endpoint", "status_code"],
)
PREDICTION_COUNT = Counter(
    "churn_predictions_total",
    "Total churn predictions issued",
    ["risk_tier"],
)
PREDICTION_LATENCY = Histogram(
    "churn_prediction_latency_seconds",
    "Model inference latency in seconds",
)


def create_app(app_settings: Settings | None = None) -> FastAPI:
    """Application factory so tests and production share identical wiring."""
    cfg = app_settings or settings
    start_time = time.monotonic()
    model_service = ModelService(model_dir=cfg.model_dir, churn_threshold=cfg.churn_threshold)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.model_service.load()
        yield

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Production-grade Telecom Customer Churn Prediction service built for "
            "AI381 Machine Learning Operations (Group 27)."
        ),
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.start_time = start_time
    app.state.model_service = model_service

    @app.middleware("http")
    async def track_requests(request: Request, call_next) -> Response:
        response = await call_next(request)
        REQUEST_COUNT.labels(
            method=request.method,
            endpoint=request.url.path,
            status_code=str(response.status_code),
        ).inc()
        return response

    @app.get("/", tags=["meta"], response_model=None)
    def root(request: Request) -> Response:
        if "text/html" in request.headers.get("accept", ""):
            return HTMLResponse(content=DASHBOARD_HTML)
        return JSONResponse(
            content={
                "service": cfg.app_name,
                "version": cfg.app_version,
                "ui": "/ui",
                "docs": "/docs",
                "health": "/health",
                "ready": "/ready",
                "predict": "/predict",
            }
        )

    @app.get("/ui", response_class=HTMLResponse, tags=["ui"])
    def dashboard() -> HTMLResponse:
        return HTMLResponse(content=DASHBOARD_HTML)

    @app.get("/health", response_model=HealthResponse, tags=["operations"])
    def health() -> HealthResponse:
        svc: ModelService = app.state.model_service
        return HealthResponse(
            status="ok" if svc.is_loaded else "degraded",
            service=cfg.app_name,
            version=cfg.app_version,
            environment=cfg.environment,
            model_loaded=svc.is_loaded,
            model_version=svc.model_version if svc.is_loaded else None,
            uptime_seconds=round(time.monotonic() - app.state.start_time, 2),
        )

    @app.get("/ready", tags=["operations"])
    def ready() -> dict[str, str]:
        svc: ModelService = app.state.model_service
        if not svc.is_loaded:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model artifact is not loaded.",
            )
        return {"status": "ready", "model_version": svc.model_version}

    @app.get("/model/info", response_model=ModelInfoResponse, tags=["model"])
    def model_info() -> ModelInfoResponse:
        svc: ModelService = app.state.model_service
        if not svc.is_loaded:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model artifact is not loaded.",
            )
        meta = svc.metadata
        return ModelInfoResponse(
            model_name=str(meta.get("model_name", "telecom-churn-classifier")),
            model_version=svc.model_version,
            model_type=str(meta.get("model_type", "unknown")),
            run_id=meta.get("run_id"),
            metrics=meta.get("metrics", {}),
            promoted_at=meta.get("promoted_at"),
            churn_threshold=svc.churn_threshold,
        )

    @app.post("/predict", response_model=PredictionResponse, tags=["inference"])
    def predict(customer: CustomerFeatures) -> PredictionResponse:
        svc: ModelService = app.state.model_service
        if not svc.is_loaded:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model artifact is not loaded.",
            )

        t0 = time.perf_counter()
        probability = svc.predict_proba([customer])[0]
        elapsed_sec = time.perf_counter() - t0
        PREDICTION_LATENCY.observe(elapsed_sec)

        risk_tier = classify_risk_tier(probability)
        PREDICTION_COUNT.labels(risk_tier=risk_tier).inc()

        return PredictionResponse(
            churn_probability=probability,
            churn_prediction=probability >= svc.churn_threshold,
            risk_tier=risk_tier,  # type: ignore[arg-type]
            risk_factors=identify_risk_factors(customer),
            model_version=svc.model_version,
            latency_ms=round(elapsed_sec * 1000.0, 2),
        )

    @app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["inference"])
    def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
        svc: ModelService = app.state.model_service
        if not svc.is_loaded:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model artifact is not loaded.",
            )

        t0 = time.perf_counter()
        probs = svc.predict_proba(payload.customers)
        elapsed_sec = time.perf_counter() - t0
        PREDICTION_LATENCY.observe(elapsed_sec)
        per_item_ms = round((elapsed_sec * 1000.0) / len(payload.customers), 2)

        results: list[PredictionResponse] = []
        for customer, prob in zip(payload.customers, probs, strict=True):
            tier = classify_risk_tier(prob)
            PREDICTION_COUNT.labels(risk_tier=tier).inc()
            results.append(
                PredictionResponse(
                    churn_probability=prob,
                    churn_prediction=prob >= svc.churn_threshold,
                    risk_tier=tier,  # type: ignore[arg-type]
                    risk_factors=identify_risk_factors(customer),
                    model_version=svc.model_version,
                    latency_ms=per_item_ms,
                )
            )

        return BatchPredictionResponse(
            count=len(results),
            model_version=svc.model_version,
            predictions=results,
        )

    @app.get("/metrics", tags=["operations"])
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()

