# syntax=docker/dockerfile:1.7
# =============================================================================
# Multi-stage build for the churn API (also used for the one-off trainer job).
#   stage 1 "builder": compile/install dependencies into an isolated venv
#   stage 2 "runtime": slim image with only the venv + source, non-root user
# =============================================================================

# ---------- Stage 1: builder -------------------------------------------------
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# ---------- Stage 2: runtime -------------------------------------------------
FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="churn-mlops-api" \
      org.opencontainers.image.description="Telco churn prediction API (FastAPI + MLflow)"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    MPLCONFIGDIR=/tmp/matplotlib

# libgomp is required at runtime by XGBoost / LightGBM-style OpenMP code.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app && useradd --system --gid app --create-home app

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=app:app src/ src/
COPY --chown=app:app api/ api/
COPY --chown=app:app configs/ configs/
COPY --chown=app:app requirements.txt .
# Optional local fallback model (populated by `make train`; may be empty).
COPY --chown=app:app models/ models/
RUN mkdir -p data/raw data/processed reports/figures && chown -R app:app /app

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
