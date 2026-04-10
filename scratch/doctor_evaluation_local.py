import pandas as pd
import sys
from pathlib import Path

# Add app to path
sys.path.append(str(Path.cwd()))
from app.services.prediction_service import load_artifacts, predict

# Initialize model
load_artifacts(Path("models"))

# Load data and sample 10 diverse patients
df = pd.read_csv("data/heart.csv")
df_sample = pd.concat([
    df[df['target'] == 1].sample(5, random_state=42),
    df[df['target'] == 0].sample(5, random_state=42)
])
df_sample = df_sample.sample(frac=1, random_state=42).reset_index(drop=True)

print("=" * 80)
print("CLINICAL CROSS-VALIDATION REPORT (10 PATIENTS)")
print("=" * 80)

for i, row in df_sample.iterrows():
    true_label = "HIGH RISK" if row['target'] == 1 else "LOW RISK"
    
    payload = {
        "age": int(row["age"]), "sex": int(row["sex"]), "cp": int(row["cp"]),
        "trestbps": int(row["trestbps"]), "chol": int(row["chol"]), "fbs": int(row["fbs"]),
        "restecg": int(row["restecg"]), "thalach": int(row["thalach"]), "exang": int(row["exang"]),
        "oldpeak": float(row["oldpeak"]), "slope": int(row["slope"]), "ca": int(row["ca"]),
        "thal": int(row["thal"])
    }
    
    res = predict(payload)
    base_score = res["risk_score"]
    base_label = res["risk_label"]
        
    print(f"\nPATIENT {i+1}  [Actual Clinical Ground Truth: {true_label}]")
    print(f"  Base Profile  : Age {payload['age']}, Sex {payload['sex']}, Chest Pain {payload['cp']}, Vessels {payload['ca']}, BP {payload['trestbps']}")
    print(f"  Prediction    : {base_label} ({base_score * 100:.1f}%)")
    
    altered_payload = payload.copy()
    if i % 3 == 0:
        altered_payload["age"] = min(payload["age"] + 15, 100)
        pert_desc = f"Age increased from {payload['age']} to {altered_payload['age']}"
    elif i % 3 == 1:
        altered_payload["ca"] = 3 if payload["ca"] == 0 else 0
        pert_desc = f"Major Vessels changed from {payload['ca']} to {altered_payload['ca']} (0 is high risk, >0 is lower risk)"
    else:
        altered_payload["cp"] = 0 if payload["cp"] != 0 else 3
        pert_desc = f"Chest pain type changed from {payload['cp']} to {altered_payload['cp']} (dataset: 0=Typical Angina)"

    res_pert = predict(altered_payload)
    pert_score = res_pert["risk_score"]
    diff = pert_score - base_score
    diff_str = f"+{diff*100:.1f}%" if diff >= 0 else f"{diff*100:.1f}%"
    
    print(f"  What-if       : {pert_desc}")
    print(f"  New Prediction: {res_pert['risk_label']} ({pert_score * 100:.1f}%)  [Difference: {diff_str}]")
print("=" * 80)
