"""
scripts/download_data.py
─────────────────────────
Fetch the UCI Cleveland Heart Disease dataset automatically.

Source: https://archive.ics.uci.edu/dataset/45/heart+disease
File:   processed.cleveland.data (303 rows, 14 columns)

The raw file uses '?' for missing values.
This script:
    1. Downloads the raw file
    2. Assigns correct column names
    3. Converts '?' → NaN
    4. Binarises the target (0 = no disease, 1–4 → 1 = disease)
    5. Drops rows with ANY missing value (6 rows total)
    6. Writes data/heart.csv ready for PostgreSQL COPY

Usage:
    python scripts/download_data.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import requests

# ── Config ────────────────────────────────────────────────────
RAW_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

# Multiple mirrors in priority order
FALLBACK_URLS = [
    # Mirror 1 — widely used Kaggle-sourced mirror
    "https://raw.githubusercontent.com/dsrscientist/dataset1/master/heartdisease.csv",
    # Mirror 2 — another common open mirror with header
    "https://raw.githubusercontent.com/sharmaroshan/Heart-UCI-Dataset/master/heart.csv",
    # Mirror 3 — GitHub reliable mirror of processed.cleveland.data
    "https://raw.githubusercontent.com/tbrownex/Hackett/master/heartDisease/data/processed.cleveland.data",
]

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
OUT_PATH = DATA_DIR / "heart.csv"


def download(url: str, timeout: int = 30) -> pd.DataFrame:
    """
    Download and parse the Cleveland dataset from `url`.

    Args:
        url:     Direct link to the raw data file.
        timeout: Request timeout in seconds.

    Returns:
        Parsed DataFrame with correct column names.

    Raises:
        requests.HTTPError: If the server returns a non-200 status.
    """
    print(f"  Downloading from: {url}")
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()

    from io import StringIO
    # Try comma-separated first (some mirrors use headers)
    try:
        df = pd.read_csv(StringIO(r.text), header=None, names=COLUMN_NAMES)
        if df.shape[1] != 14:
            raise ValueError("Column count mismatch")
    except Exception:
        # Fallback: might already have a header row
        df = pd.read_csv(StringIO(r.text))
        df.columns = COLUMN_NAMES[: len(df.columns)]

    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw Cleveland DataFrame.

    Args:
        df: Raw DataFrame with '?' as missing value sentinel.

    Returns:
        Cleaned DataFrame, binary target, no missing values.
    """
    # Replace '?' with NaN
    df = df.replace("?", pd.NA)

    # Coerce all columns to numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    df = df.dropna()
    after = len(df)
    print(f"  Dropped {before - after} rows with missing values → {after} rows remain")

    # Binarise target: 0 = no disease, 1–4 → 1 = disease
    df["target"] = (df["target"] > 0).astype(int)

    # Ensure integer types for categorical columns
    int_cols = ["age", "sex", "cp", "trestbps", "chol", "fbs",
                "restecg", "thalach", "exang", "slope", "ca", "thal", "target"]
    for col in int_cols:
        df[col] = df[col].astype(int)

    df["oldpeak"] = df["oldpeak"].astype(float)

    return df.reset_index(drop=True)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("UCI Cleveland Heart Disease — Data Download")
    print("=" * 60)

    df: pd.DataFrame | None = None

    for url in [RAW_URL] + FALLBACK_URLS:
        try:
            df = download(url)
            break
        except Exception as e:
            print(f"  ✗ Failed ({e}). Trying fallback...")

    if df is None:
        print("\nAll download sources failed.")
        print("Please download manually from:")
        print("  https://archive.ics.uci.edu/dataset/45/heart+disease")
        print(f"  Save as: {OUT_PATH}")
        sys.exit(1)

    df = clean(df)

    # Sanity checks
    assert len(df) >= 296, f"Expected ~297 rows after cleaning, got {len(df)}"
    assert set(df.columns) == set(COLUMN_NAMES), "Column mismatch after cleaning"
    assert df["target"].nunique() == 2, "Target must be binary"

    df.to_csv(OUT_PATH, index=False)

    print(f"\n  ✓ Saved {len(df)} rows → {OUT_PATH}")
    print(f"  Class distribution:\n{df['target'].value_counts().to_string()}")
    print(f"  Positive rate: {df['target'].mean():.1%}")
    print("=" * 60)


if __name__ == "__main__":
    main()
