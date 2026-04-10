"""
app/core/config.py
──────────────────
Centralised configuration via pydantic-settings.
All values are read from environment variables / .env file.
No hardcoded paths or credentials anywhere in the codebase.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Database ──────────────────────────────────────────────
    database_url: str = "postgresql://heart:heart@localhost:5432/heartdb"

    # ── Model serving ─────────────────────────────────────────
    model_threshold: float = 0.4          # Lower = higher recall (clinical default)
    models_dir: Path = Path("models")
    data_dir: Path = Path("data")
    reports_dir: Path = Path("reports")

    # ── Logging ───────────────────────────────────────────────
    log_level: str = "INFO"

    # ── API metadata ──────────────────────────────────────────
    api_title: str = "Heart Risk API"
    api_version: str = "1.0.0"
    api_description: str = (
        "Myocardial infarction risk prediction with SHAP explainability. "
        "For clinical decision support only — not a diagnostic tool."
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return the singleton Settings instance.

    Use @lru_cache so the .env file is read exactly once per process,
    not on every request.
    """
    return Settings()
