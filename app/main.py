"""
app/main.py
────────────
FastAPI application entry point.

Startup:
    1. Configure structured logging
    2. Load ML artifacts into memory (once)
    3. Mount static files for the clinical dashboard

Run locally:
    uvicorn app.main:app --reload --port 8000

Then open:
    http://localhost:8000           → Clinical dashboard
    http://localhost:8000/docs      → Interactive API docs (Swagger UI)
    http://localhost:8000/redoc     → ReDoc API docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.v1.router import router as v1_router
from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.services import prediction_service

logger = get_logger(__name__)
settings = get_settings()


# ─────────────────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Loads model artifacts once at startup; no teardown needed.
    """
    configure_logging()
    logger.info("Starting Heart Risk API v%s", settings.api_version)

    models_dir = settings.models_dir
    if not models_dir.exists():
        logger.warning(
            "Models directory not found: %s — "
            "run scripts/run_training.py before serving predictions",
            models_dir,
        )
    else:
        try:
            prediction_service.load_artifacts(
                models_dir=models_dir,
                threshold=settings.model_threshold,
            )
            logger.info("✓ Model artifacts loaded from %s", models_dir)
        except FileNotFoundError as e:
            logger.warning("%s", e)
        except Exception as e:
            logger.error("Failed to load model artifacts: %s", e, exc_info=True)

    yield

    logger.info("Shutting down Heart Risk API")


# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    description=settings.api_description,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS (allow all origins for local dev; tighten in production) ────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── API routes ───────────────────────────────────────────────────────────────
app.include_router(v1_router, prefix="/api/v1")

# ── Static dashboard ─────────────────────────────────────────────────────────
static_dir = Path("static")
if static_dir.exists():
    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")
