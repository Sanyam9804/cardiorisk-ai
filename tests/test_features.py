"""
tests/test_features.py
───────────────────────
Unit tests for ml/features.py

Verifies that:
    - engineer_features adds exactly the right derived columns
    - Computed values match clinical thresholds
    - engineer_single produces an ordered list matching FEATURES
    - Input DataFrame is never mutated
"""

from __future__ import annotations

import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.features import FEATURES, TARGET, engineer_features, engineer_single


# ── Fixtures ──────────────────────────────────────────────────
def make_row(**kwargs) -> pd.DataFrame:
    """Create a single-row DataFrame with default clinical values."""
    defaults = dict(
        age=55, sex=1, cp=2, trestbps=130, chol=220,
        fbs=0, restecg=0, thalach=140, exang=0,
        oldpeak=1.5, slope=1, ca=0, thal=2, target=0,
    )
    defaults.update(kwargs)
    return pd.DataFrame([defaults])


# ── Column presence ────────────────────────────────────────────
def test_engineer_features_adds_all_columns():
    df = make_row()
    result = engineer_features(df)
    derived = ["age_band", "high_chol", "hypertension", "tachycardia",
               "st_severe", "composite_risk"]
    for col in derived:
        assert col in result.columns, f"Missing column: {col}"


def test_engineer_features_no_mutation():
    df = make_row()
    original_cols = list(df.columns)
    _ = engineer_features(df)
    assert list(df.columns) == original_cols, "Input DataFrame was mutated"


# ── Clinical threshold checks ─────────────────────────────────
@pytest.mark.parametrize("chol,expected", [(239, 0), (240, 0), (241, 1)])
def test_high_chol_threshold(chol, expected):
    result = engineer_features(make_row(chol=chol))
    assert result["high_chol"].iloc[0] == expected, \
        f"high_chol wrong for chol={chol}"


@pytest.mark.parametrize("trestbps,expected", [(140, 0), (141, 1), (180, 1)])
def test_hypertension_threshold(trestbps, expected):
    result = engineer_features(make_row(trestbps=trestbps))
    assert result["hypertension"].iloc[0] == expected


@pytest.mark.parametrize("thalach,expected", [(150, 0), (151, 1)])
def test_tachycardia_threshold(thalach, expected):
    result = engineer_features(make_row(thalach=thalach))
    assert result["tachycardia"].iloc[0] == expected


@pytest.mark.parametrize("oldpeak,expected", [(2.0, 0), (2.1, 1), (3.5, 1)])
def test_st_severe_threshold(oldpeak, expected):
    result = engineer_features(make_row(oldpeak=oldpeak))
    assert result["st_severe"].iloc[0] == expected


# ── Age band ──────────────────────────────────────────────────
@pytest.mark.parametrize("age,expected_band", [
    (35, 0), (45, 1), (55, 2), (65, 3), (75, 4),
])
def test_age_band(age, expected_band):
    result = engineer_features(make_row(age=age))
    assert result["age_band"].iloc[0] == expected_band, \
        f"age_band wrong for age={age}"


# ── Composite risk score ──────────────────────────────────────
def test_composite_risk_max():
    """A patient with all risk factors maximised should score 5."""
    df = make_row(chol=300, trestbps=160, oldpeak=3.0, exang=1, ca=2)
    result = engineer_features(df)
    assert result["composite_risk"].iloc[0] == 5


def test_composite_risk_zero():
    """A healthy patient should score 0."""
    df = make_row(chol=200, trestbps=120, oldpeak=0.5, exang=0, ca=0)
    result = engineer_features(df)
    assert result["composite_risk"].iloc[0] == 0


# ── engineer_single ───────────────────────────────────────────
def test_engineer_single_returns_correct_length():
    row = dict(
        age=63, sex=1, cp=3, trestbps=145, chol=233, fbs=1,
        restecg=0, thalach=150, exang=0, oldpeak=2.3,
        slope=0, ca=0, thal=1,
    )
    vec = engineer_single(row)
    assert len(vec) == len(FEATURES), \
        f"Vector length {len(vec)} != expected {len(FEATURES)}"


def test_engineer_single_matches_engineer_features_order():
    row = dict(
        age=50, sex=0, cp=1, trestbps=130, chol=200, fbs=0,
        restecg=1, thalach=160, exang=0, oldpeak=0.5,
        slope=1, ca=1, thal=2,
    )
    df = pd.DataFrame([row])
    df_eng = engineer_features(df)
    expected = df_eng[FEATURES].iloc[0].tolist()
    actual = engineer_single(row)
    assert actual == pytest.approx(expected), "Feature order mismatch"
