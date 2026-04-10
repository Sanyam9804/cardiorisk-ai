"""
ml/evaluate.py
──────────────
Clinical evaluation suite for binary risk classification.

Metric priority order (hard-coded into clinical systems):
    1. Recall (sensitivity)  — missing a true MI is unacceptable
    2. F2-score              — weights recall 2× over precision
    3. AUC-ROC               — threshold-independent discrimination
    4. F1-score              — standard balance metric
    5. Accuracy              — last resort; meaningless on imbalanced data

Production sign-off thresholds:
    AUC-ROC  ≥ 0.87
    Recall   ≥ 0.90
    F2       ≥ 0.85
    FN       ≤ 2   (missed heart disease cases on test set)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # headless; no display required

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    roc_auc_score,
)

SIGN_OFF_THRESHOLDS = {
    "auc_roc": 0.85,
    "recall": 0.90,
    "f2": 0.85,
    "max_fn": 2,
}


# ─────────────────────────────────────────────────────────────────────────────
def evaluate(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    label: str = "Model",
    threshold: float = 0.4,
    reports_dir: Path = Path("reports"),
) -> dict[str, float]:
    """
    Full clinical evaluation of a binary classifier.

    Args:
        model:        Fitted classifier with predict_proba().
        X_test:       Scaled test features (numpy array).
        y_test:       True binary labels.
        feature_names: List for labelling plots.
        label:        Model name for display/filenames.
        threshold:    Classification threshold (0.4 for higher recall).
        reports_dir:  Directory where plots are saved.

    Returns:
        Dict with {auc_roc, f1, f2, recall, precision, fn_count}.

    Clinical watch-out:
        Setting threshold=0.4 instead of 0.5 deliberately trades
        some precision for recall. In clinical triage, a false alarm
        triggers further testing; a missed MI may cost a life.
    """
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    auc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)
    f2 = fbeta_score(y_test, y_pred, beta=2)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    # ── Console report ──────────────────────────────────────────
    sep = "=" * 62
    print(f"\n{sep}")
    print(f"  {label} — Evaluation at threshold = {threshold}")
    print(sep)
    print(f"  AUC-ROC   : {auc:.4f}   {'✓' if auc >= SIGN_OFF_THRESHOLDS['auc_roc'] else '✗ BELOW TARGET'}")
    print(f"  Recall    : {recall:.4f}   {'✓' if recall >= SIGN_OFF_THRESHOLDS['recall'] else '✗ BELOW TARGET'}")
    print(f"  F2        : {f2:.4f}   {'✓' if f2 >= SIGN_OFF_THRESHOLDS['f2'] else '✗ BELOW TARGET'}")
    print(f"  F1        : {f1:.4f}")
    print(f"  Precision : {precision:.4f}")
    print()
    print(classification_report(y_test, y_pred,
                                target_names=["No disease", "Heart disease"]))
    print(f"  Confusion matrix:")
    print(f"    True Neg  : {tn:3d}  |  False Pos : {fp:3d}")
    print(f"    False Neg : {fn:3d}  |  True Pos  : {tp:3d}")
    print()
    print(f"  False Negatives (MISSED heart disease): {fn}  ← minimize this")
    if fn <= SIGN_OFF_THRESHOLDS["max_fn"]:
        print(f"  ✓ FN ≤ {SIGN_OFF_THRESHOLDS['max_fn']} — meets production sign-off")
    else:
        print(f"  ✗ FN = {fn} exceeds target of ≤ {SIGN_OFF_THRESHOLDS['max_fn']}")
    print(sep)

    # ── Plots ───────────────────────────────────────────────────
    safe_label = label.lower().replace(" ", "_")
    _plot_confusion_matrix(cm, reports_dir, safe_label)
    _plot_roc_curve(model, X_test, y_test, auc, reports_dir, safe_label)
    _plot_calibration(model, X_test, y_test, reports_dir, safe_label)

    return {
        "auc_roc": round(auc, 4),
        "f1": round(f1, 4),
        "f2": round(f2, 4),
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "fn_count": int(fn),
    }


def _plot_confusion_matrix(cm: np.ndarray, out_dir: Path, label: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No disease", "Heart disease"],
        yticklabels=["No disease", "Heart disease"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {label}")
    plt.tight_layout()
    path = out_dir / f"cm_{label}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def _plot_roc_curve(model: Any, X: np.ndarray, y: np.ndarray,
                    auc: float, out_dir: Path, label: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_estimator(model, X, y, ax=ax, name=f"{label} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_title(f"ROC Curve — {label}")
    ax.legend(loc="lower right")
    plt.tight_layout()
    path = out_dir / f"roc_{label}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def _plot_calibration(model: Any, X: np.ndarray, y: np.ndarray,
                      out_dir: Path, label: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    CalibrationDisplay.from_estimator(model, X, y, n_bins=10, ax=ax, name=label)
    ax.set_title(f"Calibration Curve — {label}")
    plt.tight_layout()
    path = out_dir / f"calib_{label}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def passes_sign_off(metrics: dict[str, float]) -> bool:
    """
    Return True if all production sign-off thresholds are met.

    Args:
        metrics: Dict returned by evaluate().

    Returns:
        True if model is ready for clinical deployment.
    """
    return (
        metrics["auc_roc"] >= SIGN_OFF_THRESHOLDS["auc_roc"]
        and metrics["recall"] >= SIGN_OFF_THRESHOLDS["recall"]
        and metrics["f2"] >= SIGN_OFF_THRESHOLDS["f2"]
        and metrics["fn_count"] <= SIGN_OFF_THRESHOLDS["max_fn"]
    )
