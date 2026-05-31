# Single-container image for Azure Container Instances (ACI) deployment.
#
# Why single-container and not VM + docker-compose: Azure for Students gives
# 0 VM cores by default (quota request needed, can take 24-72h). ACI uses a
# separate quota system that's open immediately, and the project's brief
# requirement — "REST API for real-time predictions in cloud" — only needs
# the FastAPI service. MLflow tracking + registry stay on the laptop where
# the engineer iterates; production export goes via scripts/11.
#
# What's baked in:
#   - Python 3.11 + all pinned deps from requirements.txt
#   - fraudops package (editable install)
#   - deploy/azure/model_artifacts/         <- exported by scripts/11
#       model/        full mlflow.sklearn model directory
#       metadata.json {model_name, model_version, model_stage, threshold}
#
# ARTIFACT_SOURCE=local tells fraudops.serving.api to skip MLflow tracking
# and load model + threshold from /app/model_artifacts directly.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    ARTIFACT_SOURCE=local \
    LOCAL_MODEL_DIR=/app/model_artifacts \
    API_HOST=0.0.0.0 \
    API_PORT=8000

WORKDIR /app

# libgomp1 needed by LightGBM/XGBoost wheels under slim images.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first so source code changes don't bust the layer cache.
COPY requirements.txt pyproject.toml ./
RUN pip install -r requirements.txt

COPY src ./src
RUN pip install -e .

# Baked-in model artifacts (must exist at build time — run scripts/11 first).
COPY deploy/azure/model_artifacts ./model_artifacts

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -sf http://localhost:8000/health || exit 1

CMD ["uvicorn", "fraudops.serving.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
