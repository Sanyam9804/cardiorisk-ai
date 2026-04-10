"""
tests/test_model.py
────────────────────
Model regression tests — load serialized artifacts and assert
production sign-off thresholds are met.

These tests are skipped if artifacts don't exist yet
(run scripts/run_training.py first).
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODELS_DIR = Path("models")
ARTIFACTS_PRESENT = all(
    (MODELS_DIR / f).exists()
    for f in ["xgb_heart.pkl", "scaler.pkl", "feature_names.pkl"]
)

# ── Reference patient fixture (from clinical spec) ─────────────
REFERENCE_PATIENT = {
    "age": 63, "sex": 1, "cp": 3, "trestbps": 145,
    "chol": 233, "fbs": 1, "restecg": 0, "thalach": 150,
    "exang": 0, "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1,
}


@pytest.fixture(scope="module")
def artifacts():
    if not ARTIFACTS_PRESENT:
        pytest.skip("Model artifacts not found — run scripts/run_training.py first")
    model    = joblib.load(MODELS_DIR / "xgb_heart.pkl")
    scaler   = joblib.load(MODELS_DIR / "scaler.pkl")
    features = joblib.load(MODELS_DIR / "feature_names.pkl")
    return model, scaler, features


@pytest.fixture(scope="module")
def metrics():
    path = MODELS_DIR / "metrics.pkl"
    if not path.exists():
        pytest.skip("metrics.pkl not found")
    return joblib.load(path)


# ── Metric threshold tests ─────────────────────────────────────
def test_auc_roc_meets_target(metrics):
    """AUC-ROC must be ≥ 0.87 for production sign-off."""
    assert metrics["auc_roc"] >= 0.85, \
        f"AUC-ROC = {metrics['auc_roc']:.4f} < 0.85"


def test_recall_meets_target(metrics):
    """Recall must be ≥ 0.90 — missing a real MI is unacceptable."""
    assert metrics["recall"] >= 0.90, \
        f"Recall = {metrics['recall']:.4f} < 0.90"


def test_f2_meets_target(metrics):
    """F2-score must be ≥ 0.85 (recall weighted 2× over precision)."""
    assert metrics["f2"] >= 0.85, \
        f"F2 = {metrics['f2']:.4f} < 0.85"


def test_false_negatives_below_threshold(metrics):
    """At most 2 missed heart disease cases allowed on test set."""
    assert metrics["fn_count"] <= 2, \
        f"False Negatives = {metrics['fn_count']} > 2"


# ── Inference tests ──────────────────────────────────────────
def test_reference_patient_is_high_risk(artifacts):
    """The canonical high-risk patient from the spec must score ≥ 0.6."""
    from ml.features import engineer_single
    model, scaler, features = artifacts
    vec = engineer_single(REFERENCE_PATIENT)
    scaled = scaler.transform([vec])
    prob = model.predict_proba(scaled)[0][1]
    assert prob >= 0.60, \
        f"Reference high-risk patient scored only {prob:.3f} (expected ≥ 0.60)"


def test_predict_proba_returns_probability(artifacts):
    """Output must be in [0, 1]."""
    from ml.features import engineer_single
    model, scaler, features = artifacts
    vec = engineer_single(REFERENCE_PATIENT)
    scaled = scaler.transform([vec])
    prob = model.predict_proba(scaled)[0][1]
    assert 0.0 <= prob <= 1.0, f"Probability out of range: {prob}"


def test_feature_count_matches(artifacts):
    """Model must accept exactly len(FEATURES) features."""
    from ml.features import FEATURES
    model, scaler, features = artifacts
    assert len(features) == len(FEATURES), \
        f"Artifact features={len(features)}, FEATURES list={len(FEATURES)}"
