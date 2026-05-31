#!/usr/bin/env bash
# Day 7: launch the FastAPI service locally.
#
# Reads MLFLOW_TRACKING_URI / MODEL_NAME / MODEL_STAGE / API_HOST / API_PORT
# from .env. Defaults: sqlite:///mlflow.db, fraudops-classifier, Production,
# 0.0.0.0:8000.
#
# Quick smoke:
#   curl http://localhost:8000/health
#   curl http://localhost:8000/metadata
#   curl -X POST http://localhost:8000/predict -H 'content-type: application/json' \
#        -d "$(python -c 'import json; print(json.dumps([{\"Amount\": 149.62, **{f\"V{i}\": 0.0 for i in range(1,29)}}]))')"

set -euo pipefail
cd "$(dirname "$0")/.."

HOST="${API_HOST:-0.0.0.0}"
PORT="${API_PORT:-8000}"

exec .venv/Scripts/python.exe -m uvicorn fraudops.serving.api:app \
    --host "$HOST" --port "$PORT" --workers 1
