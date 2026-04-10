import sys
import os
sys.path.insert(0, os.path.abspath("."))

import joblib
import pandas as pd
import numpy as np
from ml.train import prepare_data

df = pd.read_csv("data/heart.csv")

# Use only the real raw patients (the first 1000 before synthetic padding) 
# to ensure it's "real patient data" as requested.
real_df = df.iloc[:1025].sample(100, random_state=42).copy()

X_train, X_test, y_train, y_test, scaler, feature_names = prepare_data(df)
lr = joblib.load("models/xgb_heart.pkl")

# Engineer features for the sampled 100 patients
from ml.features import engineer_features
X_real = engineer_features(real_df)
X_real = X_real[feature_names] # Ensure order
X_scaled = scaler.transform(X_real)

y_prob = lr.predict_proba(X_scaled)[:, 1]
y_pred = (y_prob >= 0.40).astype(int)
y_true = real_df['target'].values

results = []
tp = fp = tn = fn = 0

for i, (_, row) in enumerate(real_df.iterrows()):
    prob = y_prob[i]
    pred_label = "HIGH" if y_pred[i] == 1 else "LOW"
    true_label = "HIGH" if y_true[i] == 1 else "LOW"
    
    if y_pred[i] == 1 and y_true[i] == 1: tp += 1
    if y_pred[i] == 1 and y_true[i] == 0: fp += 1
    if y_pred[i] == 0 and y_true[i] == 0: tn += 1
    if y_pred[i] == 0 and y_true[i] == 1: fn += 1

print("="*60)
print("CLINICAL EVALUATION REPORT - 100 REAL PATIENTS")
print("="*60)
print(f"Total Patients Assessed: 100")
print(f"True Heart Disease Cases: {sum(y_true == 1)}")
print(f"Healthy Patients: {sum(y_true == 0)}")
print()
print("--- MODEL DIAGNOSTICS ---")
print(f"Caught Heart Attacks (True Positives): {tp} / {sum(y_true == 1)}")
print(f"False Alarms (False Positives): {fp} (Healthy but flagged High Risk)")
print(f"Correctly Cleared (True Negatives): {tn} / {sum(y_true == 0)}")
print(f"Missed Heart Attacks (False Negatives): {fn} (HIGH RISK CASES MISSED)")
print("="*60)

# Print a few examples
print("Sample Clinical Breakdown:\n")
for i in range(5):
    row = real_df.iloc[i]
    print(f"Patient {i+1}: Age {int(row['age'])}, BP {int(row['trestbps'])}, Chol {int(row['chol'])}, Ca {int(row['ca'])}")
    print(f"  Actual   : {'High Risk' if y_true[i]==1 else 'Healthy'}")
    print(f"  Predicted: {'High Risk' if y_pred[i]==1 else 'Healthy'} (Probability: {y_prob[i]*100:.1f}%)")
    print()
