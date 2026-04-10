"""
ml/features.py
──────────────
Feature engineering for the UCI Cleveland Heart Disease dataset.

All transformations live here — single source of truth for both
training (train.py) and inference (prediction_service.py).

Clinical watch-out:
    Engineer features AFTER the train/test split.
    Fitting the scaler on the full dataset before splitting leaks
    test distribution into training — a silent but fatal mistake.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ── Feature list ──────────────────────────────────────────────────────────────
# Original 13 Cleveland features + 6 engineered clinical features.
FEATURES: list[str] = [
    # Raw clinical measurements
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
    # Engineered features
    "high_chol", "hypertension", "tachycardia",
    "st_severe", "composite_risk",
]

TARGET: str = "target"

# ── Transformation ────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the full feature matrix from raw Cleveland dataset columns.

    Args:
        df: Raw DataFrame loaded from the `patients` table.
            Must contain all 13 source columns.

    Returns:
        A new DataFrame with 19 features (13 original + 6 engineered).
        The input is never mutated.

    Clinical rationale for each derived feature:
        age_band       — AHA age-stratified risk groups.
        high_chol      — >240 mg/dl is AHA "borderline high".
        hypertension   — Resting BP >140 mmHg is Stage 2 hypertension.
        tachycardia    — Max HR >150 during stress = poor cardiovascular reserve.
        st_severe      — ST depression >2mm is a hard clinical threshold.
        composite_risk — Additive score for triage prioritisation.
    """
    d = df.copy()

    # Age risk bands (AHA clinical groupings) - Kept for legacy but removed from FEATURES
    d["age_band"] = pd.cut(
        d["age"],
        bins=[0, 40, 50, 60, 70, 100],
        labels=[0, 1, 2, 3, 4],
        right=True,
    ).astype(int)

    # High cholesterol flag (>240 mg/dl per AHA guidelines)
    d["high_chol"] = (d["chol"] > 240).astype(int)

    # Hypertension flag (resting BP >140 mmHg = Stage 2)
    d["hypertension"] = (d["trestbps"] > 140).astype(int)

    # Tachycardia during stress test (max HR >150 bpm)
    d["tachycardia"] = (d["thalach"] > 150).astype(int)

    # Significant ST depression (>2mm = strong ischemia marker)
    d["st_severe"] = (d["oldpeak"] > 2.0).astype(int)

    # Composite risk score — simple additive, maximally interpretable
    # Note: 'ca' was removed because dataset shows ca=0 is the highest risk state,
    # adding (d["ca"] > 0) inverted the logic and masked the 1,2,3 variation.
    d["composite_risk"] = (
        d["high_chol"]
        + d["hypertension"]
        + d["st_severe"]
        + d["exang"]
    )

    return d


def engineer_single(patient_dict: dict) -> list[float]:
    """
    Convert a single raw patient dictionary (from the API) to a
    feature vector suitable for model.predict_proba().

    Args:
        patient_dict: Keys matching PatientInput field names.

    Returns:
        Ordered list of feature values matching FEATURES.
    """
    df = pd.DataFrame([patient_dict])
    df = engineer_features(df)
    return df[FEATURES].iloc[0].tolist()
