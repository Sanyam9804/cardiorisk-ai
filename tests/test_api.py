"""
tests/test_api.py
──────────────────
Integration tests for the FastAPI prediction endpoint.

Uses httpx.AsyncClient + pytest-asyncio for async testing.
The model artifacts don't need to exist — we mock the service layer.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# ── Build a mock service so tests don't require trained models ──
MOCK_RESULT = {
    "risk_score": 0.812,
    "risk_label": "HIGH",
    "confidence": "81.2%",
    "top_reasons": [
        {"feature": "ca",      "impact": 0.312, "direction": "increases_risk", "raw_shap": 0.312},
        {"feature": "cp",      "impact": 0.287, "direction": "increases_risk", "raw_shap": 0.287},
        {"feature": "oldpeak", "impact": 0.201, "direction": "increases_risk", "raw_shap": 0.201},
    ],
}

HIGH_RISK_PATIENT = {
    "age": 63, "sex": 1, "cp": 3, "trestbps": 145,
    "chol": 233, "fbs": 1, "restecg": 0, "thalach": 150,
    "exang": 0, "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1,
}


@pytest.fixture
def mock_service():
    with patch("app.services.prediction_service.is_loaded", return_value=True), \
         patch("app.services.prediction_service.predict", return_value=MOCK_RESULT):
        yield


@pytest.fixture
def app_with_mock(mock_service):
    from app.main import app
    return app


# ── Async test client ─────────────────────────────────────────
@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_predict_high_risk_patient(app_with_mock):
    """High-risk patient should return risk_label=HIGH and top_reasons."""
    async with AsyncClient(
        transport=ASGITransport(app=app_with_mock), base_url="http://test"
    ) as client:
        response = await client.post("/api/v1/predict", json=HIGH_RISK_PATIENT)

    assert response.status_code == 200
    body = response.json()
    assert body["risk_label"] == "HIGH"
    assert body["risk_score"] == pytest.approx(0.812, abs=0.001)
    assert len(body["top_reasons"]) == 3
    assert body["disclaimer"] is not None


@pytest.mark.anyio
async def test_predict_returns_feature_contributions(app_with_mock):
    """All top_reasons must have feature, impact, direction fields."""
    async with AsyncClient(
        transport=ASGITransport(app=app_with_mock), base_url="http://test"
    ) as client:
        response = await client.post("/api/v1/predict", json=HIGH_RISK_PATIENT)

    body = response.json()
    for reason in body["top_reasons"]:
        assert "feature" in reason
        assert "impact" in reason
        assert "direction" in reason
        assert reason["direction"] in ("increases_risk", "decreases_risk")
        assert reason["impact"] >= 0


@pytest.mark.anyio
async def test_predict_rejects_invalid_age(app_with_mock):
    """Age out of range [18,100] should return 422 Unprocessable."""
    bad_patient = {**HIGH_RISK_PATIENT, "age": 150}
    async with AsyncClient(
        transport=ASGITransport(app=app_with_mock), base_url="http://test"
    ) as client:
        response = await client.post("/api/v1/predict", json=bad_patient)
    assert response.status_code == 422


@pytest.mark.anyio
async def test_predict_rejects_missing_field(app_with_mock):
    """Missing required field should return 422."""
    incomplete = {k: v for k, v in HIGH_RISK_PATIENT.items() if k != "oldpeak"}
    async with AsyncClient(
        transport=ASGITransport(app=app_with_mock), base_url="http://test"
    ) as client:
        response = await client.post("/api/v1/predict", json=incomplete)
    assert response.status_code == 422


@pytest.mark.anyio
async def test_predict_rejects_invalid_thal(app_with_mock):
    """thal=0 is not a valid clinical value (range 1–3)."""
    bad_patient = {**HIGH_RISK_PATIENT, "thal": 0}
    async with AsyncClient(
        transport=ASGITransport(app=app_with_mock), base_url="http://test"
    ) as client:
        response = await client.post("/api/v1/predict", json=bad_patient)
    assert response.status_code == 422


@pytest.mark.anyio
async def test_health_endpoint(app_with_mock):
    """Health endpoint must return status=ok."""
    async with AsyncClient(
        transport=ASGITransport(app=app_with_mock), base_url="http://test"
    ) as client:
        response = await client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
