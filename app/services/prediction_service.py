"""
app/services/prediction_service.py
────────────────────────────────────
Orchestrates raw patient input → feature engineering → scaling →
model inference → SHAP explanation → structured response.

Audit trail:
    Every call is logged with a request ID and the prediction outcome.
    Patient input values ARE logged at DEBUG level (no identifiers).
    Patient identifiers are NEVER passed into this layer.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.core.logging import get_logger
from ml.explain import explain_patient
from ml.features import FEATURES, engineer_single

logger = get_logger(__name__)

# ── Loaded once at startup, stored as module-level globals ────────────────────
_model: Any | None = None
_scaler: Any | None = None
_explainer: Any | None = None
_feature_names: list[str] | None = None
_threshold: float = 0.4


def load_artifacts(models_dir: Path, threshold: float = 0.4) -> None:
    """
    Load model artifacts from disk into memory.
    Called once during FastAPI startup.

    Args:
        models_dir: Directory containing .pkl artifacts.
        threshold:  Decision threshold for risk_label.

    Raises:
        FileNotFoundError: If any required artifact is missing.
    """
    global _model, _scaler, _explainer, _feature_names, _threshold

    required = {
        "xgb_heart.pkl": None,
        "scaler.pkl": None,
        "shap_explainer.pkl": None,
        "feature_names.pkl": None,
    }

    for fname in required:
        path = models_dir / fname
        if not path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {path}\n"
                "Run: python scripts/run_training.py"
            )
        required[fname] = joblib.load(path)

    _model = required["xgb_heart.pkl"]
    _scaler = required["scaler.pkl"]
    _explainer = required["shap_explainer.pkl"]
    _feature_names = required["feature_names.pkl"]
    _threshold = threshold

    logger.info("Model artifacts loaded | threshold=%.2f | features=%d",
                threshold, len(_feature_names))


def is_loaded() -> bool:
    """Return True if artifacts are in memory."""
    return all(x is not None for x in [_model, _scaler, _explainer, _feature_names])


def predict(patient_dict: dict[str, Any]) -> dict[str, Any]:
    """
    Run full inference pipeline on a single patient.

    Args:
        patient_dict: Keys matching PatientInput fields (no PII).

    Returns:
        Dict with risk_score, risk_label, confidence, top_reasons.

    Raises:
        RuntimeError: If artifacts are not loaded.
        ValueError:   If feature engineering fails.
    """
    if not is_loaded():
        raise RuntimeError("Model artifacts not loaded. Call load_artifacts() first.")

    request_id = str(uuid.uuid4())[:8]  # Short ID for log correlation (no PII)
    logger.debug("Prediction request | req_id=%s", request_id)

    # 1. Feature engineering → ordered feature vector
    feature_vector = engineer_single(patient_dict)

    # 2. Scale using the training scaler
    row_array = np.array(feature_vector).reshape(1, -1)
    row_scaled = _scaler.transform(row_array)

    # 3. Predict probability
    prob = float(_model.predict_proba(row_scaled)[0][1])
    risk_label = "HIGH" if prob >= _threshold else "LOW"

    # 4. SHAP explanation
    explanation = explain_patient(
        _explainer,
        row_scaled,
        _feature_names,
        threshold=_threshold,
        top_n=3,
    )

    logger.info(
        "Prediction complete | req_id=%s | score=%.3f | label=%s | "
        "top_feature=%s",
        request_id,
        prob,
        risk_label,
        explanation["top_reasons"][0]["feature"] if explanation["top_reasons"] else "n/a",
    )

    return {
        "risk_score": round(prob, 3),
        "risk_label": risk_label,
        "confidence": f"{round(prob * 100, 1)}%",
        "top_reasons": explanation["top_reasons"],
    }
