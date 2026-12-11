# ==============================================================================
# Stage 1: Builder - install runtime dependencies into an isolated virtualenv
# ==============================================================================
FROM python:3.13-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt \
    && pip uninstall -y pip setuptools wheel 2>/dev/null || true \
    && rm -rf /opt/venv/lib/python3.13/site-packages/pip* \
              /opt/venv/lib/python3.13/site-packages/setuptools* \
              /opt/venv/lib/python3.13/site-packages/wheel*

# ==============================================================================
# Stage 2: Runtime - minimal, non-root production image (Lab 2 best practices)
# ==============================================================================
FROM python:3.13-slim AS runtime

RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/* \
              /usr/local/lib/python3.13/ensurepip \
              /usr/local/lib/python3.13/site-packages/pip* \
              /usr/local/lib/python3.13/site-packages/setuptools* \
              /usr/local/lib/python3.13/site-packages/wheel* \
              /usr/local/bin/pip*

LABEL org.opencontainers.image.title="telecom-churn-service" \
    org.opencontainers.image.description="Production-grade Telecom Customer Churn ML Service (AI381 Group 27)" \
    org.opencontainers.image.source="https://github.com/salemali7/ai381-telecom-churn"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    CHURN_MODEL_DIR="/app/models/production" \
    CHURN_ENVIRONMENT="production"

# Create non-root user and group (UID/GID 10001)
RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --shell /usr/sbin/nologin --create-home appuser

WORKDIR /app

# Copy only the virtualenv, application code, and promoted production model
COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appgroup src/ /app/src/
COPY --chown=appuser:appgroup models/production/ /app/models/production/

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
