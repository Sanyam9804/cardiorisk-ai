"""
scripts/db_setup.py
────────────────────
Create the PostgreSQL schema and bulk-load heart.csv into it.

Idempotent: safe to run multiple times.
    - CREATE TABLE IF NOT EXISTS (no error if table exists)
    - TRUNCATE before reload to avoid duplicate rows

Usage:
    DATABASE_URL=postgresql://heart:heart@localhost:5432/heartdb \
    DATA_DIR=data \
    python scripts/db_setup.py

Clinical watch-out:
    patient_id is a server-generated UUID — it is NEVER derived from
    real patient data, so it carries no re-identification risk.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
CSV_PATH = DATA_DIR / "heart.csv"

DDL = """
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS patients (
    patient_id  UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    age         INTEGER     NOT NULL,
    sex         SMALLINT    NOT NULL,   -- 1=male, 0=female
    cp          SMALLINT    NOT NULL,   -- chest pain type 0-3
    trestbps    INTEGER,                -- resting BP (mm Hg)
    chol        INTEGER,                -- serum cholesterol (mg/dl)
    fbs         SMALLINT,               -- fasting blood sugar >120: 1=true
    restecg     SMALLINT,               -- resting ECG results 0-2
    thalach     INTEGER,                -- max heart rate achieved
    exang       SMALLINT,               -- exercise-induced angina
    oldpeak     FLOAT,                  -- ST depression vs rest
    slope       SMALLINT,               -- ST segment slope 0-2
    ca          SMALLINT,               -- major vessels colored 0-3
    thal        SMALLINT,               -- thalassemia 1=normal 2=fixed 3=reversible
    target      SMALLINT    NOT NULL,   -- 0=no disease, 1=disease
    created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_patients_target ON patients(target);
CREATE INDEX IF NOT EXISTS idx_patients_age    ON patients(age);
"""


def create_schema(engine) -> None:
    """
    Create the patients table and indexes if they don't exist.

    Args:
        engine: SQLAlchemy engine connected to the target database.
    """
    print("  Creating schema...")
    with engine.begin() as conn:
        conn.execute(text(DDL))
    print("  ✓ Schema ready")


def load_csv(engine, csv_path: Path) -> int:
    """
    Bulk-load heart.csv into the patients table using SQLAlchemy
    (cross-platform; avoids COPY file-path issues in Docker).

    Args:
        engine:   SQLAlchemy engine.
        csv_path: Path to the cleaned heart.csv.

    Returns:
        Number of rows inserted.
    """
    print(f"  Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)

    required_cols = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
    ]
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")

    df = df[required_cols]  # only columns that map to the table

    with engine.begin() as conn:
        # Truncate first so re-runs don't duplicate rows
        conn.execute(text("TRUNCATE patients RESTART IDENTITY CASCADE"))

    df.to_sql(
        "patients",
        engine,
        if_exists="append",
        index=False,
        method="multi",
        chunksize=500,
    )

    print(f"  ✓ Inserted {len(df)} rows")
    return len(df)


def verify(engine) -> None:
    """
    Quick sanity check: print row count + class distribution.

    Args:
        engine: SQLAlchemy engine.
    """
    with engine.connect() as conn:
        total = conn.execute(text("SELECT COUNT(*) FROM patients")).scalar()
        pos = conn.execute(
            text("SELECT COUNT(*) FROM patients WHERE target = 1")
        ).scalar()

    print(f"\n  DB verification:")
    print(f"    Total rows  : {total}")
    print(f"    Heart disease (1) : {pos}  ({pos/total:.1%})")
    print(f"    No disease    (0) : {total-pos}  ({(total-pos)/total:.1%})")


def main() -> None:
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        print("ERROR: DATABASE_URL environment variable not set.")
        print("Example: postgresql://heart:heart@localhost:5432/heartdb")
        sys.exit(1)

    if not CSV_PATH.exists():
        print(f"ERROR: {CSV_PATH} not found. Run scripts/download_data.py first.")
        sys.exit(1)

    print("=" * 60)
    print("Heart Disease DB Setup")
    print("=" * 60)

    try:
        engine = create_engine(database_url, pool_pre_ping=True)
        # Test connection
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("  ✓ Connected to PostgreSQL")
    except OperationalError as e:
        print(f"\nERROR: Cannot connect to database.\n  {e}")
        print("\nIs PostgreSQL running? Try: docker compose up -d postgres")
        sys.exit(1)

    create_schema(engine)
    load_csv(engine, CSV_PATH)
    verify(engine)

    print("\n  ✓ DB setup complete — ready for training.")
    print("=" * 60)


if __name__ == "__main__":
    main()
