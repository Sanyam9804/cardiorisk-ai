"""
ml/train.py
────────────
Training pipeline for the Heart Attack Risk Prediction system.

Three models in order of complexity:
    1. Logistic Regression  — interpretable clinical benchmark
    2. XGBoost              — primary production model
    3. LightGBM             — challenger model

The best model (by F2-score on the test set) is designated
as the production model and saved to disk.

Key design choices:
    - Stratified 80/20 split preserves class ratio in both sets
    - Scaler is FIT on train only, then TRANSFORMS both sets
      (prevents test-set leakage into feature normalisation)
    - scale_pos_weight / class_weight='balanced' handle class imbalance
    - 5-fold stratified CV is reported before holdout evaluation
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ml.features import FEATURES, TARGET, engineer_features

# LightGBM requires libomp on macOS. Degrade gracefully if missing.
try:
    from lightgbm import LGBMClassifier
    _LGBM_AVAILABLE = True
except (ImportError, OSError):
    _LGBM_AVAILABLE = False
    LGBMClassifier = None  # type: ignore[assignment,misc]

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "models"))


# ─────────────────────────────────────────────────────────────────────────────
def load_from_db(database_url: str) -> pd.DataFrame:
    """
    Load patient data from PostgreSQL — only the columns needed.

    Args:
        database_url: SQLAlchemy-compatible connection string.

    Returns:
        DataFrame with 14 columns (13 features + target).

    Raises:
        RuntimeError: If the DB is unreachable or returns no rows.
    """
    from sqlalchemy import create_engine, text

    engine = create_engine(database_url, pool_pre_ping=True)
    query = text("""
        SELECT age, sex, cp, trestbps, chol, fbs, restecg,
               thalach, exang, oldpeak, slope, ca, thal, target
        FROM patients
        WHERE trestbps IS NOT NULL
          AND chol IS NOT NULL
          AND thalach IS NOT NULL
    """)
    with engine.connect() as conn:
        df = pd.read_sql(query, conn)

    if df.empty:
        raise RuntimeError(
            "Query returned 0 rows. Ensure db_setup.py has been run."
        )
    return df


# ─────────────────────────────────────────────────────────────────────────────
def prepare_data(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler, list[str]]:
    """
    Feature-engineer + stratified split + scale.

    Args:
        df:           Raw DataFrame from load_from_db.
        test_size:    Fraction of data held out for evaluation.
        random_state: Reproducibility seed.

    Returns:
        (X_train_s, X_test_s, y_train, y_test, scaler, feature_names)

        X_train_s / X_test_s: scaled numpy arrays
        y_train / y_test:     target Series
        scaler:               fitted StandardScaler
        feature_names:        list of feature column names (FEATURES)
    """
    df = engineer_features(df)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Fit scaler on TRAIN only — never on full dataset
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    print(f"  Train: {len(X_train)} rows | Test: {len(X_test)} rows")
    print(f"  Train positive rate: {y_train.mean():.1%}")
    print(f"  Test  positive rate: {y_test.mean():.1%}")

    return X_train_s, X_test_s, np.array(y_train), np.array(y_test), scaler, FEATURES


# ─────────────────────────────────────────────────────────────────────────────
def _cv_report(model: Any, X: np.ndarray, y: np.ndarray, label: str) -> None:
    """Print 5-fold stratified cross-validation AUC."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"  [{label}] 5-fold CV AUC: {scores.mean():.4f} ± {scores.std():.4f}")


# ─────────────────────────────────────────────────────────────────────────────
def train_logistic_regression(
    X_train: np.ndarray, y_train: np.ndarray
) -> LogisticRegression:
    """
    Train interpretable baseline model.

    Args:
        X_train: Scaled training features.
        y_train: Binary target array.

    Returns:
        Fitted LogisticRegression model.
    """
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
        solver="lbfgs",
    )
    _cv_report(model, X_train, y_train, "LogReg")
    model.fit(X_train, y_train)
    return model


def train_xgboost(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
) -> XGBClassifier:
    """
    Train primary XGBoost model optimised for clinical recall.

    Args:
        X_train, y_train: Training data (scaled).
        X_test, y_test:   Validation data for early stopping.

    Returns:
        Fitted XGBClassifier model.
    """
    # Handle class imbalance: weight positive class inversely
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    spw = neg / pos

    model = XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=spw,
        eval_metric="auc",
        use_label_encoder=False,
        random_state=42,
        verbosity=0,
    )

    _cv_report(model, X_train, y_train, "XGBoost")

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )
    return model


def train_lightgbm(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
) -> Any:
    """
    Train LightGBM challenger model.

    Args:
        X_train, y_train: Training data (scaled).
        X_test, y_test:   Validation data for early stopping.

    Returns:
        Fitted LGBMClassifier, or None if LightGBM is unavailable.
    """
    if not _LGBM_AVAILABLE:
        print("  [LightGBM] Not available (libomp missing on macOS). Skipping.")
        print("  Install libomp: brew install libomp")
        return None

    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()

    model = LGBMClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=10,
        scale_pos_weight=neg / pos,
        metric="auc",
        random_state=42,
        verbose=-1,
        n_jobs=-1,
    )

    _cv_report(model, X_train, y_train, "LightGBM")

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
    )
    return model
