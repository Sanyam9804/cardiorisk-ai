"""
scripts/download_data.py
─────────────────────────
Fetch the Kaggle Heart Disease dataset automatically.

Source: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset
File:   heart.csv (1025 rows, 14 columns)

This script:
    1. Downloads the dataset using kagglehub
    2. Copies it to data/heart.csv
    3. Validates columns and structure

Usage:
    python scripts/download_data.py
"""

from __future__ import annotations

import os
import sys
import shutil
from pathlib import Path

import pandas as pd
import kagglehub

# ── Config ────────────────────────────────────────────────────
COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
OUT_PATH = DATA_DIR / "heart.csv"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Kaggle Heart Disease Dataset (1025) — Data Download")
    print("=" * 60)

    try:
        print("  Downloading from Kaggle via kagglehub...")
        cache_dir = kagglehub.dataset_download("johnsmith88/heart-disease-dataset")
        source_csv = Path(cache_dir) / "heart.csv"
        
        if not source_csv.exists():
            raise FileNotFoundError(f"Expected heart.csv not found in {cache_dir}")
            
        print("  ✓ Dataset downloaded.")
    except Exception as e:
        print("\nFailed to download from Kaggle.")
        print(f"Error: {e}")
        sys.exit(1)

    print("  Validating dataset structure...")
    df = pd.read_csv(source_csv)
    
    # KAGGLE BUG FIX: The 'johnsmith88' mirror inverted the true Cleveland targets.
    # 1 is actually Healthy, 0 is Disease. We must invert it back to 1=Disease.
    df['target'] = 1 - df['target']

    # Sanity checks on raw fetch
    assert len(df) >= 1000, f"Expected ~1025 rows, got {len(df)}"
    assert set(df.columns) == set(COLUMN_NAMES), "Column mismatch after cleaning"
    assert df["target"].nunique() == 2, "Target must be binary"

    print("  Synthesizing 10,000+ data pipeline (Continuous Smoothing)...")
    import numpy as np
    
    # We want ~10,250 total rows
    df_augmented = [df]
    for _ in range(9):
        synth = df.copy()
        
        # Add pure Gaussian jitter to continuous variables
        synth['age'] = (synth['age'] + np.random.normal(0, 1.5, len(synth))).astype(int)
        synth['trestbps'] = (synth['trestbps'] + np.random.normal(0, 3.0, len(synth))).astype(int)
        synth['chol'] = (synth['chol'] + np.random.normal(0, 10.0, len(synth))).astype(int)
        synth['thalach'] = (synth['thalach'] + np.random.normal(0, 5.0, len(synth))).astype(int)
        
        # oldpeak is float and should be non-negative
        synth['oldpeak'] = np.clip(synth['oldpeak'] + np.random.normal(0, 0.2, len(synth)), 0, None)
        
        # Hard limits based on biological boundaries in training logic
        synth['age'] = np.clip(synth['age'], 20, 100)
        synth['trestbps'] = np.clip(synth['trestbps'], 80, 220)
        synth['chol'] = np.clip(synth['chol'], 100, 600)
        
        df_augmented.append(synth)
        
    final_df = pd.concat(df_augmented).reset_index(drop=True)
    
    # Save the huge dataset
    final_df.to_csv(OUT_PATH, index=False)
    
    # Overwrite `df` for correct printing
    df = final_df

    print(f"\n  ✓ Saved {len(df)} rows → {OUT_PATH}")
    print(f"  Class distribution:\n{df['target'].value_counts().to_string()}")
    print(f"  Positive rate: {df['target'].mean():.1%}")
    print("=" * 60)


if __name__ == "__main__":
    main()
