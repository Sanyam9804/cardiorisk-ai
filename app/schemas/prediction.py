"""
app/schemas/prediction.py
──────────────────────────
Pydantic v2 request/response schemas for the prediction endpoint.

Field ranges are derived from the Cleveland dataset + clinical bounds.
Strict validation acts as the first line of defence against malformed
clinical input reaching the model.

Privacy note: No patient identifiers (name, DOB, MRN) are included
in any of these schemas — by design.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PatientInput(BaseModel):
    """
    Raw clinical measurements for a single patient.
    All 13 UCI Cleveland features; no PII fields.
    """

    age: int = Field(
        ..., ge=18, le=100,
        description="Age in years (18–100)",
        json_schema_extra={"example": 63},
    )
    sex: int = Field(
        ..., ge=0, le=1,
        description="Sex: 1 = male, 0 = female",
        json_schema_extra={"example": 1},
    )
    cp: int = Field(
        ..., ge=0, le=3,
        description="Chest pain type: 0=typical angina, 1=atypical, 2=non-anginal, 3=asymptomatic",
        json_schema_extra={"example": 3},
    )
    trestbps: int = Field(
        ..., ge=80, le=220,
        description="Resting blood pressure (mm Hg)",
        json_schema_extra={"example": 145},
    )
    chol: int = Field(
        ..., ge=100, le=600,
        description="Serum cholesterol (mg/dl)",
        json_schema_extra={"example": 233},
    )
    fbs: int = Field(
        ..., ge=0, le=1,
        description="Fasting blood sugar >120 mg/dl: 1=true, 0=false",
        json_schema_extra={"example": 1},
    )
    restecg: int = Field(
        ..., ge=0, le=2,
        description="Resting ECG: 0=normal, 1=ST-T abnormality, 2=LV hypertrophy",
        json_schema_extra={"example": 0},
    )
    thalach: int = Field(
        ..., ge=60, le=220,
        description="Maximum heart rate achieved (bpm)",
        json_schema_extra={"example": 150},
    )
    exang: int = Field(
        ..., ge=0, le=1,
        description="Exercise-induced angina: 1=yes, 0=no",
        json_schema_extra={"example": 0},
    )
    oldpeak: float = Field(
        ..., ge=0.0, le=8.0,
        description="ST depression induced by exercise relative to rest (mm)",
        json_schema_extra={"example": 2.3},
    )
    slope: int = Field(
        ..., ge=0, le=2,
        description="Slope of peak exercise ST segment: 0=upsloping, 1=flat, 2=downsloping",
        json_schema_extra={"example": 0},
    )
    ca: int = Field(
        ..., ge=0, le=3,
        description="Number of major vessels (0–3) colored by fluoroscopy",
        json_schema_extra={"example": 0},
    )
    thal: int = Field(
        ..., ge=1, le=3,
        description="Thalassemia: 1=normal, 2=fixed defect, 3=reversible defect",
        json_schema_extra={"example": 1},
    )


class FeatureContribution(BaseModel):
    """A single SHAP-derived feature contribution."""
    feature: str
    impact: float       # |SHAP value|
    direction: Literal["increases_risk", "decreases_risk"]
    raw_shap: float     # signed SHAP value for charting


class PredictionResponse(BaseModel):
    """
    Full prediction response returned to the caller.

    risk_score:   Calibrated probability [0.0, 1.0]
    risk_label:   'HIGH' if risk_score >= threshold, else 'LOW'
    confidence:   Human-readable percentage string
    top_reasons:  Top-3 SHAP-derived feature contributions
    disclaimer:   Mandatory clinical context statement
    """
    risk_score: float
    risk_label: Literal["HIGH", "LOW"]
    confidence: str
    top_reasons: list[FeatureContribution]
    disclaimer: str = "For clinical decision support only. Not a diagnostic tool."
    model_version: str = "xgb_heart_v1"


class HealthResponse(BaseModel):
    status: str
    model: str
    model_loaded: bool


class ReadyResponse(BaseModel):
    status: str
    model_loaded: bool
    db_reachable: bool
