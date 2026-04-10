"""
scripts/run_training.py
────────────────────────
End-to-end training entrypoint.

Workflow:
    1. Load from PostgreSQL (no leakage — query excludes patient_id)
    2. Profile data (null counts, ranges, class balance)
    3. Feature engineer + stratified split + scale
    4. Train LR (baseline) + XGBoost + LightGBM
    5. Evaluate each model at threshold=0.4
    6. Select best by F2-score
    7. Generate SHAP global summary on test set
    8. Save all artifacts to models/ directory

Usage:
    DATABASE_URL=postgresql://heart:heart@localhost:5432/heartdb \
    MODELS_DIR=models \
    python scripts/run_training.py

Production sign-off (all must pass):
    AUC-ROC  >= 0.87
    Recall   >= 0.90
    F2       >= 0.85
    FN       <= 2
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Make sure repository root is on the path when run directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.evaluate import evaluate, passes_sign_off
from ml.explain import build_explainer, explain_global
from ml.features import FEATURES, TARGET
from ml.train import (
    load_from_db,
    prepare_data,
    train_lightgbm,
    train_logistic_regression,
    train_xgboost,
)

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "models"))
REPORTS_DIR = Path("reports")
THRESHOLD = float(os.environ.get("MODEL_THRESHOLD", "0.4"))


# ─────────────────────────────────────────────────────────────────────────────
def profile(df: pd.DataFrame) -> None:
    """Print a quick data quality report."""
    print("\n── Data Profile ──────────────────────────────────────")
    profile_df = pd.DataFrame({
        "dtype":   df.dtypes,
        "nulls_%": (df.isnull().mean() * 100).round(1),
        "unique":  df.nunique(),
        "min":     df.min(),
        "max":     df.max(),
    })
    print(profile_df.to_string())
    print()
    print(f"  Shape: {df.shape}")
    print(f"  Target distribution:\n{df[TARGET].value_counts().to_string()}")
    pos_rate = df[TARGET].mean()
    print(f"  Positive rate: {pos_rate:.1%}")
    if pos_rate < 0.30 or pos_rate > 0.70:
        print("  ⚠  Class imbalance >70/30 — class_weight/scale_pos_weight applied")
    print("──────────────────────────────────────────────────────\n")


# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        print("ERROR: DATABASE_URL environment variable not set.")
        sys.exit(1)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 62)
    print("  Heart Attack Risk — Training Pipeline")
    print("=" * 62)

    # ── Step 1: Load from DB ─────────────────────────────────────
    print("\n[1/7] Loading data from PostgreSQL...")
    df = load_from_db(database_url)
    print(f"  ✓ Loaded {len(df)} rows")

    # ── Step 2: Profile ──────────────────────────────────────────
    print("\n[2/7] Profiling data...")
    profile(df)

    # ── Step 3: Prepare ──────────────────────────────────────────
    print("[3/7] Feature engineering + split + scaling...")
    X_train, X_test, y_train, y_test, scaler, feature_names = prepare_data(df)
    print("  ✓ Data prepared")

    # ── Step 4: Train ─────────────────────────────────────────────
    print("\n[4/7] Training models...")

    print("\n  → Logistic Regression (baseline):")
    lr = train_logistic_regression(X_train, y_train)

    print("\n  → XGBoost (primary):")
    xgb = train_xgboost(X_train, y_train, X_test, y_test)

    print("\n  → LightGBM (challenger):")
    lgbm = train_lightgbm(X_train, y_train, X_test, y_test)

    print("  ✓ All models trained")

    # ── Step 5: Evaluate ──────────────────────────────────────────
    print("\n[5/7] Evaluating models...")

    metrics_lr = evaluate(lr, X_test, y_test, feature_names,
                          label="Logistic Regression",
                          threshold=THRESHOLD, reports_dir=REPORTS_DIR)

    metrics_xgb = evaluate(xgb, X_test, y_test, feature_names,
                           label="XGBoost",
                           threshold=THRESHOLD, reports_dir=REPORTS_DIR)

    metrics_lgbm = evaluate(lgbm, X_test, y_test, feature_names,
                            label="LightGBM",
                            threshold=THRESHOLD, reports_dir=REPORTS_DIR)

    # ── Step 6: Select best model ─────────────────────────────────
    print("\n[6/7] Selecting best model by F2-score...")
    candidates = [
        ("XGBoost",  xgb,  metrics_xgb),
        ("LightGBM", lgbm, metrics_lgbm),
    ]
    best_label, best_model, best_metrics = max(candidates, key=lambda x: x[2]["f2"])
    print(f"  ✓ Best model: {best_label} (F2={best_metrics['f2']:.4f})")

    if passes_sign_off(best_metrics):
        print(f"  ✅ PRODUCTION SIGN-OFF PASSED — {best_label} is ready for deployment")
    else:
        print("  ⚠  SIGN-OFF FAILED — review thresholds before deploying")
        print(f"     AUC-ROC: {best_metrics['auc_roc']} (need ≥0.87)")
        print(f"     Recall:  {best_metrics['recall']} (need ≥0.90)")
        print(f"     F2:      {best_metrics['f2']} (need ≥0.85)")
        print(f"     FN:      {best_metrics['fn_count']} (need ≤2)")

    # ── Step 7: SHAP ─────────────────────────────────────────────
    print("\n[7/7] Building SHAP explainer and global plot...")
    explainer = build_explainer(best_model, X_train)
    explain_global(explainer, X_test, feature_names,
                   reports_dir=REPORTS_DIR, label=best_label.lower())
    print("  ✓ SHAP explainer ready")

    # ── Save artifacts ────────────────────────────────────────────
    print("\n── Saving artifacts ──────────────────────────────────")
    joblib.dump(best_model, MODELS_DIR / "xgb_heart.pkl")
    joblib.dump(lr,         MODELS_DIR / "lr_baseline.pkl")
    joblib.dump(scaler,     MODELS_DIR / "scaler.pkl")
    joblib.dump(explainer,  MODELS_DIR / "shap_explainer.pkl")
    joblib.dump(feature_names, MODELS_DIR / "feature_names.pkl")
    joblib.dump(best_metrics,  MODELS_DIR / "metrics.pkl")

    print(f"  ✓ All artifacts saved to {MODELS_DIR}/")
    print()

    # Final metrics summary
    print("=" * 62)
    print(f"  FINAL METRICS ({best_label})")
    print("=" * 62)
    for k, v in best_metrics.items():
        print(f"    {k:<14}: {v}")
    print("=" * 62)


if __name__ == "__main__":
    main()
