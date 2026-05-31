"""FastAPI service for fraud predictions.

Three endpoints:
  GET  /health     — liveness + whether the model loaded
  GET  /metadata   — model name/version/stage/threshold + feature list
  POST /predict    — score one or more transactions

Two loaders, selected by env var ARTIFACT_SOURCE:
  registry (default)  — load from MLflow Registry models:/<name>/<stage> URI.
                        Used on the laptop where mlflow.db lives next door.
  local               — load mlflow.sklearn model from LOCAL_MODEL_DIR/model
                        plus metadata.json sidecar. Used in the ACI deployment
                        where the model+threshold are baked into the image
                        (no MLflow server reachable from the container).

Design notes (for viva defense):
- Model is loaded ONCE at startup via FastAPI's lifespan handler, kept on
  app.state. Per-request loading would add hundreds of ms and burn disk I/O.
- create_app(loader) factory: production wires up the registry/local loader
  via env; tests pass a stub loader and exercise the API without touching
  MLflow or the filesystem.
- Predict accepts a single transaction object OR a list. Internally we
  always normalize to a list so the response shape is uniform.
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from mlflow.tracking import MlflowClient

from fraudops.config import CONFIG
from fraudops.features.transform import FEATURE_COLUMNS
from fraudops.registry.promote import read_threshold
from fraudops.serving.schema import (
    HealthResponse,
    MetadataResponse,
    PredictBatchRequest,
    Prediction,
    PredictResponse,
    Transaction,
)


@dataclass(frozen=True)
class ServingArtifacts:
    model: object              # sklearn pipeline with predict_proba
    threshold: float
    model_name: str
    model_version: str
    model_stage: str
    feature_names: list[str]


Loader = Callable[[], ServingArtifacts]


def load_from_registry() -> ServingArtifacts:
    """Production loader: pull model + threshold tag from MLflow Registry."""
    mlflow.set_tracking_uri(CONFIG.mlflow_tracking_uri)
    client = MlflowClient()

    uri = f"models:/{CONFIG.model_name}/{CONFIG.model_stage}"
    model = mlflow.sklearn.load_model(uri)
    latest = client.get_latest_versions(CONFIG.model_name, stages=[CONFIG.model_stage])
    if not latest:
        raise RuntimeError(f"no version of {CONFIG.model_name} at stage {CONFIG.model_stage}")
    mv = latest[0]
    threshold = read_threshold(client, CONFIG.model_name, mv.version)

    # Drop "Time" — model was trained without it; serving never sees it.
    feature_names = [c for c in FEATURE_COLUMNS if c != "Time"]

    # mv.version comes back as int from MlflowClient.get_latest_versions in
    # MLflow 2.13; the API contract is string — cast here so downstream is uniform.
    return ServingArtifacts(
        model=model,
        threshold=threshold,
        model_name=CONFIG.model_name,
        model_version=str(mv.version),
        model_stage=mv.current_stage,
        feature_names=feature_names,
    )


def load_from_local(model_dir: str | Path | None = None) -> ServingArtifacts:
    """Cloud loader: read model + metadata baked into the image at LOCAL_MODEL_DIR.

    Directory layout:
        <dir>/model/        mlflow.sklearn model artifact (load_model accepts a path)
        <dir>/metadata.json {model_name, model_version, model_stage, threshold}
    """
    base = Path(model_dir or os.getenv("LOCAL_MODEL_DIR", "/app/model_artifacts"))
    if not base.exists():
        raise FileNotFoundError(f"LOCAL_MODEL_DIR does not exist: {base}")

    model = mlflow.sklearn.load_model(str(base / "model"))
    meta = json.loads((base / "metadata.json").read_text())

    feature_names = [c for c in FEATURE_COLUMNS if c != "Time"]
    return ServingArtifacts(
        model=model,
        threshold=float(meta["threshold"]),
        model_name=str(meta["model_name"]),
        model_version=str(meta["model_version"]),
        model_stage=str(meta.get("model_stage", "Production")),
        feature_names=feature_names,
    )


def _select_loader() -> Loader:
    src = os.getenv("ARTIFACT_SOURCE", "registry").lower()
    if src == "local":
        return load_from_local
    if src == "registry":
        return load_from_registry
    raise ValueError(f"ARTIFACT_SOURCE must be 'registry' or 'local', got {src!r}")


def _score_batch(model, transactions: Sequence[Transaction]) -> list[float]:
    df = pd.DataFrame([t.model_dump() for t in transactions])
    probs = model.predict_proba(df)[:, 1]
    return [float(p) for p in probs]


def create_app(loader: Loader = load_from_registry) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.artifacts = loader()
            app.state.load_error = None
        except Exception as exc:  # do not crash startup — /health reports it
            app.state.artifacts = None
            app.state.load_error = str(exc)
        yield

    app = FastAPI(title="FraudOps API", version="0.1.0", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def landing() -> str:
        a = app.state.artifacts
        status_color = "#1b804e" if a is not None else "#c0392b"
        status_text = "operational" if a is not None else "degraded"
        model_line = (
            f"{a.model_name} · v{a.model_version} · stage {a.model_stage}"
            if a is not None else "model not loaded"
        )
        return f"""<!doctype html><html><head><meta charset="utf-8">
<title>FraudOps API</title>
<style>
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Inter,sans-serif;
          background:#0F1E3D; color:#fff; min-height:100vh;
          display:flex; align-items:center; justify-content:center; padding:2rem; }}
  .card {{ max-width:760px; width:100%; background:#fff; color:#1a1a1a;
           border-radius:12px; padding:3rem 3.5rem;
           box-shadow:0 20px 60px rgba(0,0,0,.35); }}
  h1 {{ margin:0 0 .25rem; font-size:2.6rem; color:#0F1E3D; letter-spacing:-.02em; }}
  .sub {{ color:#666; font-size:1.05rem; margin-bottom:2rem; }}
  .status {{ display:inline-block; padding:.25rem .75rem; border-radius:999px;
             background:{status_color}; color:#fff; font-weight:600; font-size:.85rem; }}
  .model {{ font-family:'JetBrains Mono',Consolas,monospace; font-size:.95rem;
            background:#F0F4FA; padding:.6rem 1rem; border-radius:6px;
            margin:.75rem 0 2rem; color:#0F1E3D; }}
  h2 {{ font-size:1.1rem; color:#0F1E3D; margin:2rem 0 .75rem;
        text-transform:uppercase; letter-spacing:.05em; }}
  a {{ display:block; padding:.85rem 1rem; margin:.4rem 0;
       background:#F0F4FA; color:#0F1E3D; text-decoration:none;
       border-radius:6px; font-weight:500; transition:background .15s; }}
  a:hover {{ background:#0F1E3D; color:#fff; }}
  a code {{ font-family:'JetBrains Mono',Consolas,monospace; font-size:.85rem;
            color:inherit; opacity:.7; margin-left:.5rem; }}
  .meta {{ margin-top:2rem; padding-top:1.5rem; border-top:1px solid #e5e5e5;
           color:#888; font-size:.85rem; }}
  .meta a {{ display:inline; padding:0; background:transparent;
             color:#0F1E3D; font-weight:500; }}
  .meta a:hover {{ background:transparent; text-decoration:underline; }}
</style></head>
<body><div class="card">
  <span class="status">{status_text}</span>
  <h1>FraudOps</h1>
  <div class="sub">Credit-card fraud detection · End-to-end MLOps capstone</div>
  <div class="model">{model_line}</div>

  <h2>Endpoints</h2>
  <a href="/docs"><strong>Interactive API explorer (Swagger UI)</strong> <code>/docs</code></a>
  <a href="/health"><strong>Health check</strong> <code>/health</code></a>
  <a href="/metadata"><strong>Model metadata</strong> <code>/metadata</code></a>
  <a href="/docs#/default/predict_predict_post"><strong>Predict fraud</strong> <code>POST /predict</code></a>

  <div class="meta">
    AIN-3009 · Bahçeşehir University · Mohamed Alkhozendar ·
    <a href="https://github.com/m7md-aiman/fraudops">source on GitHub</a>
  </div>
</div></body></html>"""

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        loaded = app.state.artifacts is not None
        return HealthResponse(status="ok" if loaded else "degraded", model_loaded=loaded)

    @app.get("/metadata", response_model=MetadataResponse)
    def metadata() -> MetadataResponse:
        a = app.state.artifacts
        if a is None:
            raise HTTPException(status_code=503, detail=f"model not loaded: {app.state.load_error}")
        return MetadataResponse(
            model_name=a.model_name,
            model_version=a.model_version,
            model_stage=a.model_stage,
            threshold=a.threshold,
            feature_names=a.feature_names,
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictBatchRequest) -> PredictResponse:
        a = app.state.artifacts
        if a is None:
            raise HTTPException(status_code=503, detail=f"model not loaded: {app.state.load_error}")

        # Normalize: RootModel[list[Transaction]] always exposes .root as a list.
        transactions = payload.root
        if len(transactions) == 0:
            raise HTTPException(status_code=422, detail="empty transaction list")

        probs = _score_batch(a.model, transactions)
        # Decision: probability >= threshold -> fraud.
        # >= (not >) matters when probabilities saturate at the threshold value
        # (LogReg champion's threshold ~ 0.9999999... lands on saturated scores).
        preds = [Prediction(probability=p, is_fraud=(p >= a.threshold)) for p in probs]
        return PredictResponse(
            model_name=a.model_name,
            model_version=a.model_version,
            threshold=a.threshold,
            predictions=preds,
        )

    return app


# Module-level app for `uvicorn fraudops.serving.api:app`.
# Loader picked from ARTIFACT_SOURCE env var; defaults to registry for local dev.
app = create_app(loader=_select_loader())
