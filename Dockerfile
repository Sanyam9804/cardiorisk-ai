# ── Builder stage ─────────────────────────────────────────────
FROM python:3.9-slim AS builder

WORKDIR /build
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Final stage ───────────────────────────────────────────────
FROM python:3.9-slim

LABEL maintainer="heart-risk-system"
LABEL description="Heart Attack Risk Prediction API"

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source and models
COPY app/         ./app/
COPY ml/          ./ml/
COPY scripts/     ./scripts/
COPY static/      ./static/
COPY models/      ./models/

# Non-root user for security
RUN adduser --disabled-password --gecos "" appuser && \
    mkdir -p /app/reports && \
    chown -R appuser:appuser /app
USER appuser

# Expose default port but allow override via Render/Cloud Env Var
ENV PORT=7860
EXPOSE 7860

CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}
