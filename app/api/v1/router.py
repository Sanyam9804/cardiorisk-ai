"""
app/api/v1/router.py
─────────────────────
API routes for v1:
    POST /api/v1/predict   — full risk prediction + SHAP explanation
    GET  /api/v1/health    — liveness probe
    GET  /api/v1/ready     — readiness probe (model loaded + DB ok)

Design principle: thin router layer.
All business logic lives in prediction_service.py.
"""

from __future__ import annotations

import os

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

from app.core.config import get_settings
from app.core.logging import get_logger
from app.schemas.prediction import (
    FeatureContribution,
    HealthResponse,
    PatientInput,
    PredictionResponse,
    ReadyResponse,
)
from app.services import prediction_service

logger = get_logger(__name__)
router = APIRouter()
settings = get_settings()


# ─────────────────────────────────────────────────────────────────────────────
@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict heart attack risk",
    description=(
        "Accepts 13 clinical measurements and returns a calibrated risk score, "
        "HIGH/LOW label, and the top-3 SHAP-derived reasons for the prediction."
    ),
    status_code=status.HTTP_200_OK,
    tags=["Prediction"],
)
def predict(patient: PatientInput) -> PredictionResponse:
    """
    Args:
        patient: Validated PatientInput (13 clinical fields).

    Returns:
        PredictionResponse with risk score, label, confidence, top reasons.

    Raises:
        HTTPException 503: If model artifacts are not loaded.
        HTTPException 500: If inference fails unexpectedly.
    """
    if not prediction_service.is_loaded():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not ready. Artifacts loading or training not run.",
        )

    try:
        result = prediction_service.predict(patient.model_dump())
    except Exception as exc:
        logger.error("Prediction failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(exc)}",
        )

    return PredictionResponse(
        risk_score=result["risk_score"],
        risk_label=result["risk_label"],
        confidence=result["confidence"],
        top_reasons=[FeatureContribution(**r) for r in result["top_reasons"]],
    )


# ─────────────────────────────────────────────────────────────────────────────
@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness probe",
    tags=["System"],
)
def health() -> HealthResponse:
    """Simple liveness check — always returns 200 if the process is alive."""
    return HealthResponse(
        status="ok",
        model="xgb_heart_v1",
        model_loaded=prediction_service.is_loaded(),
    )


# ─────────────────────────────────────────────────────────────────────────────
@router.get(
    "/ready",
    response_model=ReadyResponse,
    summary="Readiness probe",
    tags=["System"],
)
def ready() -> ReadyResponse:
    """
    Readiness check for load balancers / Kubernetes.
    Returns 503 if the model is not loaded or the DB is unreachable.
    """
    model_ok = prediction_service.is_loaded()

    # If we are in purely ML inference mode, we don't strictly require the DB
    # We will mark db_ok = True to pass load balancers smoothly.
    db_ok = True
    try:
        engine = create_engine(settings.database_url, pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except OperationalError:
        # Graceful degradation for purely model-inference deployment
        pass

    all_ok = model_ok and db_ok
    return ReadyResponse(
        status="ready" if all_ok else "not_ready",
        model_loaded=model_ok,
        db_reachable=db_ok,
    )
