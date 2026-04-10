import pandas as pd
import requests
import json
import random

# Load data and sample 10 diverse patients
df = pd.read_csv("data/heart.csv")
# Sample evenly from target 0 and 1
df_sample = pd.concat([
    df[df['target'] == 1].sample(5, random_state=42),
    df[df['target'] == 0].sample(5, random_state=42)
])
df_sample = df_sample.sample(frac=1, random_state=42).reset_index(drop=True) # shuffle

API_URL = "http://127.0.0.1:8000/api/v1/predict"

print("# Clinical Cross-Validation Report (10 Patients)")
print("-" * 80)

for i, row in df_sample.iterrows():
    true_label = "HIGH RISK" if row['target'] == 1 else "LOW RISK"
    
    # Baseline payload
    payload = {
        "age": int(row["age"]),
        "sex": int(row["sex"]),
        "cp": int(row["cp"]),
        "trestbps": int(row["trestbps"]),
        "chol": int(row["chol"]),
        "fbs": int(row["fbs"]),
        "restecg": int(row["restecg"]),
        "thalach": int(row["thalach"]),
        "exang": int(row["exang"]),
        "oldpeak": float(row["oldpeak"]),
        "slope": int(row["slope"]),
        "ca": int(row["ca"]),
        "thal": int(row["thal"])
    }
    
    # Baseline API call
    try:
        r = requests.post(API_URL, json=payload, timeout=5)
        res = r.json()
        base_score = res["risk_score"]
        base_label = res["risk_label"]
    except Exception as e:
        print(f"Error calling API: {e}")
        break
        
    print(f"Patient {i+1} [True: {true_label}]")
    print(f"  Base Profile : Age {payload['age']}, Sex {payload['sex']}, Chest Pain {payload['cp']}, Vessels {payload['ca']}, BP {payload['trestbps']}")
    print(f"  Prediction   : {base_label} ({base_score * 100:.1f}%)")
    
    # What-if perturbation
    # Choose a perturbation based on what's interesting for this patient
    altered_payload = payload.copy()
    if i % 3 == 0:
        # Increase age significantly
        altered_payload["age"] = min(payload["age"] + 15, 100)
        pert_desc = f"Age increased from {payload['age']} to {altered_payload['age']}"
    elif i % 3 == 1:
        # Change vessels
        altered_payload["ca"] = 3 if payload["ca"] == 0 else 0
        pert_desc = f"Major Vessels changed from {payload['ca']} to {altered_payload['ca']}"
    else:
        # Change chest pain
        altered_payload["cp"] = 0 if payload["cp"] != 0 else 3
        pert_desc = f"Chest pain type changed from {payload['cp']} to {altered_payload['cp']}"

    # Perturbed API call
    r_pert = requests.post(API_URL, json=altered_payload)
    res_pert = r_pert.json()
    pert_score = res_pert["risk_score"]
    
    diff = pert_score - base_score
    diff_str = f"+{diff*100:.1f}%" if diff >= 0 else f"{diff*100:.1f}%"
    print(f"  What-if scenario : {pert_desc}")
    print(f"  New Prediction : {res_pert['risk_label']} ({pert_score * 100:.1f}%) -> Diff: {diff_str}")
    print("-" * 80)
