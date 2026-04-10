"""
ml/explain.py
──────────────
SHAP-based explainability for XGBoost and LightGBM models.

Every prediction exposes a per-patient explanation listing the top-N
features that drove the risk score — this is what the clinician sees.

Why SHAP (not LIME or permutation importance)?
    - TreeSHAP is exact (not approximate) for tree ensembles
    - Additive decomposition: shap values sum to model output
    - Consistent: feature that always matters globally gets high SHAP
    - Fast enough for real-time inference (<10ms per patient)

Clinical watch-out:
    SHAP values explain the model's learned patterns, not causal
    medical relationships. A low SHAP value for 'ca' might mean
    the model already assigned risk via correlated features (cp, slope).
    Always present SHAP to clinicians alongside clinical context.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import shap


# ─────────────────────────────────────────────────────────────────────────────
def build_explainer(model: Any, X_train: np.ndarray) -> shap.TreeExplainer:
    """
    Build a TreeExplainer (exact SHAP for tree ensembles).

    Args:
        model:   Fitted XGBClassifier or LGBMClassifier.
        X_train: Training data (numpy array) used as background.

    Returns:
        shap.Explainer instance (LinearExplainer or TreeExplainer).
    """
    if "LogisticRegression" in str(type(model)):
        return shap.LinearExplainer(model, shap.sample(X_train, min(100, len(X_train))))
    explainer = shap.TreeExplainer(
        model,
        data=shap.sample(X_train, min(100, len(X_train))),
        feature_perturbation="interventional",
    )
    return explainer


def explain_global(
    explainer: Any,
    X_test: np.ndarray,
    feature_names: list[str],
    reports_dir: Path = Path("reports"),
    label: str = "model",
    n_samples: int = 50,
) -> np.ndarray:
    """
    Generate and save a global SHAP summary plot (dot plot).

    Args:
        explainer:     Fitted shap.TreeExplainer.
        X_test:        Test feature matrix.
        feature_names: Column names for labelling.
        reports_dir:   Directory to save the plot.
        label:         Model name for filename.
        n_samples:     How many test rows to include in plot.

    Returns:
        SHAP values array, shape (n_samples, n_features).
    """
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    X_sample = X_test[:n_samples]
    shap_values = explainer.shap_values(X_sample)

    # For binary classifiers some backends return list; take positive class
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=feature_names,
        show=False,
        plot_type="dot",
        max_display=15,
    )
    plt.title(f"SHAP Feature Importance — {label}")
    plt.tight_layout()
    path = reports_dir / f"shap_summary_{label}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved SHAP summary: {path}")

    return shap_values


def explain_patient(
    explainer: Any,
    patient_row: np.ndarray,
    feature_names: list[str],
    threshold: float = 0.4,
    top_n: int = 3,
) -> dict[str, Any]:
    """
    Explain a single patient's risk prediction.

    Args:
        explainer:     Fitted shap explainer (Linear or Tree).
        patient_row:   Scaled feature vector, shape (1, n_features) or (n_features,).
        feature_names: Ordered list of feature names.
        threshold:     Decision threshold; determines risk_label.
        top_n:         Number of top reasons to return.

    Returns:
        {
            "risk_score":  float   — calibrated probability [0, 1]
            "risk_label":  str     — "HIGH" | "LOW"
            "top_reasons": list of {"feature": str, "impact": float, "direction": str}
        }

    Example (high-risk patient):
        {
            "risk_score": 0.81,
            "risk_label": "HIGH",
            "top_reasons": [
                {"feature": "ca", "impact": 0.312, "direction": "increases_risk"},
                {"feature": "cp", "impact": 0.287, "direction": "increases_risk"},
                {"feature": "oldpeak", "impact": 0.201, "direction": "increases_risk"},
            ]
        }
    """
    row = np.array(patient_row).reshape(1, -1)
    shap_values = explainer.shap_values(row)

    if isinstance(shap_values, list):
        sv = shap_values[1][0]
    else:
        sv = shap_values[0]

    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)):
        expected = expected[1]

    # Risk score = sigmoid of (expected_value + sum of SHAP values)
    raw_logit = float(expected) + float(sv.sum())
    risk_score = float(1 / (1 + np.exp(-raw_logit)))
    risk_score = round(min(max(risk_score, 0.0), 1.0), 3)

    # Sort features by absolute SHAP impact
    pairs = sorted(
        zip(feature_names, sv.tolist()),
        key=lambda x: abs(x[1]),
        reverse=True,
    )

    top_reasons = [
        {
            "feature": f,
            "impact": round(abs(v), 4),
            "direction": "increases_risk" if v > 0 else "decreases_risk",
            "raw_shap": round(v, 4),
        }
        for f, v in pairs[:top_n]
    ]

    return {
        "risk_score": risk_score,
        "risk_label": "HIGH" if risk_score >= threshold else "LOW",
        "top_reasons": top_reasons,
    }
