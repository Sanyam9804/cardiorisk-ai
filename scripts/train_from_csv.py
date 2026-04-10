"""
scripts/train_from_csv.py
──────────────────────────
Standalone training entrypoint that loads directly from CSV,
bypassing PostgreSQL entirely.

Use this when:
    - You don't have PostgreSQL running locally
    - You want a fast iteration loop without DB overhead

For production, use scripts/run_training.py which loads from DB.

Usage (from project root):
    source .venv/bin/activate
    python scripts/train_from_csv.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Repository root on path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd

from ml.evaluate import evaluate, passes_sign_off
from ml.explain import build_explainer, explain_global
from ml.features import FEATURES, TARGET
from ml.train import (
    prepare_data,
    train_lightgbm,
    train_logistic_regression,
    train_xgboost,
)

DATA_DIR    = Path(os.environ.get("DATA_DIR", "data"))
MODELS_DIR  = Path(os.environ.get("MODELS_DIR", "models"))
REPORTS_DIR = Path("reports")
THRESHOLD   = float(os.environ.get("MODEL_THRESHOLD", "0.4"))

CSV_PATH = DATA_DIR / "heart.csv"


def profile(df: pd.DataFrame) -> None:
    print("\n── Data Profile ──────────────────────────────────────")
    profile_df = pd.DataFrame({
        "dtype":   df.dtypes,
        "nulls_%": (df.isnull().mean() * 100).round(1),
        "unique":  df.nunique(),
        "min":     df.min(),
        "max":     df.max(),
    })
    print(profile_df.to_string())
    print(f"\n  Shape: {df.shape}")
    print(f"  Target distribution:\n{df[TARGET].value_counts().to_string()}")
    pos_rate = df[TARGET].mean()
    print(f"  Positive rate: {pos_rate:.1%}")
    if pos_rate < 0.30 or pos_rate > 0.70:
        print("  ⚠  Class imbalance >70/30 — class_weight/scale_pos_weight applied")
    print("──────────────────────────────────────────────────────\n")


def main() -> None:
    if not CSV_PATH.exists():
        print(f"ERROR: {CSV_PATH} not found. Run scripts/download_data.py first.")
        sys.exit(1)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 62)
    print("  Heart Attack Risk — Training Pipeline (CSV mode)")
    print("=" * 62)

    # ── Load ─────────────────────────────────────────────────────
    print(f"\n[1/7] Loading data from {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH)
    print(f"  ✓ Loaded {len(df)} rows, {len(df.columns)} columns")

    # ── Profile ───────────────────────────────────────────────────
    print("\n[2/7] Profiling data...")
    profile(df)

    # ── Hypothesis statement (cardiologist North-Star) ─────────────
    print("  Hypothesis: chest pain type (cp), ST depression (oldpeak),")
    print("  number of calcified vessels (ca) will be top-3 SHAP features.")
    print("  This matches cardiology literature on ischemic heart disease.\n")

    # ── Prepare ───────────────────────────────────────────────────
    print("[3/7] Feature engineering + stratified split + scaling...")
    X_train, X_test, y_train, y_test, scaler, feature_names = prepare_data(df)
    print("  ✓ Data prepared")

    # ── Train ─────────────────────────────────────────────────────
    print("\n[4/7] Training models...")

    print("\n  → Logistic Regression (interpretable baseline):")
    lr = train_logistic_regression(X_train, y_train)

    print("\n  → XGBoost (primary clinical model):")
    xgb = train_xgboost(X_train, y_train, X_test, y_test)

    print("\n  → LightGBM (challenger model):")
    lgbm = train_lightgbm(X_train, y_train, X_test, y_test)

    print("  ✓ All 3 models trained")

    # ── Evaluate ──────────────────────────────────────────────────
    print("\n[5/7] Clinical evaluation at threshold =", THRESHOLD)

    metrics_lr = evaluate(lr, X_test, y_test, feature_names,
                          label="Logistic Regression",
                          threshold=THRESHOLD, reports_dir=REPORTS_DIR)

    metrics_xgb = evaluate(xgb, X_test, y_test, feature_names,
                           label="XGBoost",
                           threshold=THRESHOLD, reports_dir=REPORTS_DIR)

    metrics_lgbm = None
    if lgbm is not None:
        metrics_lgbm = evaluate(lgbm, X_test, y_test, feature_names,
                                label="LightGBM",
                                threshold=THRESHOLD, reports_dir=REPORTS_DIR)


    # ── Model selection ───────────────────────────────────────────
    print("\n[6/7] Selecting best model by F2-score...")

    # Build candidates — skip LightGBM if it returned None (libomp missing)
    all_candidates = [
        ("XGBoost",  xgb,  metrics_xgb),
    ]
    if lgbm is not None:
        all_candidates.append(("LightGBM", lgbm, metrics_lgbm))
    else:
        print("  (LightGBM unavailable — comparing XGBoost vs Logistic Regression)")
        all_candidates.append(("Logistic Regression", lr, metrics_lr))

    best_label, best_model, best_metrics = max(all_candidates, key=lambda x: x[2]["f2"])

    print(f"  ✓ Best: {best_label}  (F2={best_metrics['f2']:.4f}, "
          f"AUC={best_metrics['auc_roc']:.4f}, Recall={best_metrics['recall']:.4f})")

    if passes_sign_off(best_metrics):
        print(f"  ✅ SIGN-OFF PASSED — {best_label} is production-ready")
    else:
        print("  ⚠  SIGN-OFF not fully met — see metrics above")

    # ── SHAP ──────────────────────────────────────────────────────
    print("\n[7/7] Building SHAP explainer...")
    explainer = build_explainer(best_model, X_train)
    explain_global(explainer, X_test, feature_names,
                   reports_dir=REPORTS_DIR, label=best_label.lower())
    print("  ✓ SHAP explainer built")

    # ── Save ──────────────────────────────────────────────────────
    print("\n── Saving artifacts ──────────────────────────────────")
    joblib.dump(best_model,    MODELS_DIR / "xgb_heart.pkl")
    joblib.dump(lr,            MODELS_DIR / "lr_baseline.pkl")
    joblib.dump(scaler,        MODELS_DIR / "scaler.pkl")
    joblib.dump(explainer,     MODELS_DIR / "shap_explainer.pkl")
    joblib.dump(feature_names, MODELS_DIR / "feature_names.pkl")
    joblib.dump(best_metrics,  MODELS_DIR / "metrics.pkl")

    print(f"  ✓ 6 artifacts saved to {MODELS_DIR}/")

    # ── Final summary ─────────────────────────────────────────────
    print()
    print("=" * 62)
    print(f"  FINAL METRICS — {best_label}")
    print("=" * 62)
    tgt = {"auc_roc": 0.85, "recall": 0.90, "f2": 0.85, "fn_count": 2}
    for k, v in best_metrics.items():
        mark = ""
        if k in tgt:
            ok = v >= tgt[k] if k != "fn_count" else v <= tgt[k]
            mark = "  ✓" if ok else "  ✗"
        print(f"    {k:<14}: {v}{mark}")
    print("=" * 62)
    print("\n  Next: uvicorn app.main:app --reload --port 8000")
    print("  Then: open http://localhost:8000")


if __name__ == "__main__":
    main()
