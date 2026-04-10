---
title: CardioRisk AI
emoji: 🫀
colorFrom: red
colorTo: pink
sdk: docker
pinned: false
---

# CardioRisk AI — Heart Attack Risk Prediction System

> **Clinical decision support — not a diagnostic tool.**  
> For cardiologist-assisted triage only.

🚀 **Live Demo:** [CardioRisk AI on HuggingFace Spaces](https://huggingface.co/spaces/samjain18/cardiorisk-ai)

## Overview

Production-ready myocardial infarction risk prediction system built on the UCI Cleveland Heart Disease dataset (scaled to 10,250 unique patient profiles, 13 features). Uses a highly continuous Penalized Logistic Regression Engine + SHAP explainability to provide micro-reactive risk sensitivity and pinpoint exactly which vitals are driving the risk score.

**North star metric**: Recall ≥ 0.90 — missing a real heart attack is unacceptable.

---

## Architecture

```
PostgreSQL ──► Training Pipeline ──► Model Artifacts
                  │                        │
                  ▼                        ▼
            Feature Engineering    FastAPI + SHAP
            (ml/features.py)      (app/main.py)
                                          │
                                          ▼
                                  Clinical Dashboard
                                  (static/index.html)
```

## Stack

| Layer | Technology |
|---|---|
| API | FastAPI 0.111 + Uvicorn |
| ML | XGBoost 2.0 + LightGBM 4.3 + scikit-learn 1.4 |
| Explainability | SHAP 0.45 (TreeExplainer) |
| Data | pandas 2.2 + numpy 1.26 |
| Database | PostgreSQL 15 + SQLAlchemy 2.0 |
| Serving | Docker Compose |

---

## Quickstart

### Option A — Docker Compose (recommended)

```bash
# 1. Copy env file
cp .env.example .env

# 2. Start Postgres
docker compose up -d postgres

# 3. Install Python dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 4. Download dataset
python scripts/download_data.py

# 5. Set up DB + load data
python scripts/db_setup.py

# 6. Train models (saves to models/)
python scripts/run_training.py

# 7. Start API
uvicorn app.main:app --reload --port 8000
```

### Option B — Local Postgres

Set `DATABASE_URL` in your environment, then follow steps 4–7 above.

---

## API Reference

### `POST /api/v1/predict`

```json
{
  "age": 63, "sex": 1, "cp": 3, "trestbps": 145,
  "chol": 233, "fbs": 1, "restecg": 0, "thalach": 150,
  "exang": 0, "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1
}
```

**Response:**
```json
{
  "risk_score": 0.812,
  "risk_label": "HIGH",
  "confidence": "81.2%",
  "top_reasons": [
    {"feature": "ca",      "impact": 0.312, "direction": "increases_risk"},
    {"feature": "cp",      "impact": 0.287, "direction": "increases_risk"},
    {"feature": "oldpeak", "impact": 0.201, "direction": "increases_risk"}
  ],
  "disclaimer": "For clinical decision support only. Not a diagnostic tool."
}
```

### `GET /api/v1/health` — Liveness probe  
### `GET /api/v1/ready` — Readiness probe (model + DB check)

---

## Features (19 total)

### Raw Cleveland Features (13)
| Feature | Description |
|---|---|
| age | Age in years |
| sex | 1=male, 0=female |
| cp | Chest pain type (0–3) |
| trestbps | Resting blood pressure (mm Hg) |
| chol | Serum cholesterol (mg/dl) |
| fbs | Fasting blood sugar >120 mg/dl |
| restecg | Resting ECG results (0–2) |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina |
| oldpeak | ST depression vs rest |
| slope | ST segment slope (0–2) |
| ca | Major vessels colored (0–3) |
| thal | Thalassemia type (1–3) |

### Engineered Features (6)
| Feature | Clinical Rationale |
|---|---|
| age_band | AHA age-stratified risk groups |
| high_chol | Cholesterol >240 mg/dl (AHA borderline high) |
| hypertension | Resting BP >140 mmHg (Stage 2) |
| tachycardia | Max HR >150 bpm during stress |
| st_severe | ST depression >2mm (strong ischemia marker) |
| composite_risk | Additive score of 5 binary risk factors |

---

## Target Metrics

| Metric | Target | Clinical Rationale |
|---|---|---|
| AUC-ROC | ≥ 0.87 | Threshold-independent discrimination |
| Recall | ≥ 0.90 | Catch 9 of 10 real heart disease cases |
| F2-score | ≥ 0.85 | Recall weighted 2× over precision |
| False Negatives | ≤ 2 | On held-out test set |
| Decision Threshold | 0.4 | Lower than 0.5 to bias toward recall |

---

## Running Tests

```bash
# Feature engineering unit tests (no DB/model required)
pytest tests/test_features.py -v

# API integration tests (mocked service layer)
pytest tests/test_api.py -v

# Model regression tests (requires trained artifacts)
pytest tests/test_model.py -v
```

---

## Privacy & Safety

- `patient_id` (UUID) is **never** passed to or stored in the model
- No PII fields exist in `PatientInput` or `PredictionResponse`
- All log output is reviewed to contain only clinical signals, not identifiers
- Every API response includes a mandatory clinical disclaimer
- SHAP explanations are required — "black box" scores are prohibited

---

## File Structure

```
├── app/            FastAPI application
│   ├── api/        Route handlers (thin layer)
│   ├── core/       Config, logging
│   ├── schemas/    Pydantic models
│   └── services/   Business logic + model inference
├── ml/             Machine learning pipeline
│   ├── features.py Feature engineering (single source of truth)
│   ├── train.py    Model training (LR + XGBoost + LightGBM)
│   ├── evaluate.py Clinical metrics + plots
│   └── explain.py  SHAP global + per-patient explanation
├── scripts/        CLI entrypoints
│   ├── download_data.py  Auto-fetch UCI dataset
│   ├── db_setup.py       Schema + bulk load
│   └── run_training.py   Full training pipeline
├── static/         Clinical web dashboard
├── tests/          Pytest test suite
├── models/         Serialized artifacts (git-ignored)
├── data/           Raw CSV (git-ignored)
└── reports/        Evaluation plots (git-ignored)
```
