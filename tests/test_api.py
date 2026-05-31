"""FastAPI service tests — model is mocked.

Spinning up a real MLflow server in CI is overkill; the loader factory in
create_app lets us substitute a stub that yields fixed predictions. We
exercise health, metadata, predict happy-path, predict with bad payloads,
and the degraded path when the loader raises at startup.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fraudops.serving.api import ServingArtifacts, create_app


class _FixedModel:
    """Returns predict_proba that's a function of Amount, so tests can predict it."""
    def predict_proba(self, df):
        probs = np.clip(df["Amount"].to_numpy() / 1000.0, 0.0, 1.0)
        return np.column_stack([1 - probs, probs])


def _ok_artifacts(threshold: float = 0.5) -> ServingArtifacts:
    return ServingArtifacts(
        model=_FixedModel(),
        threshold=threshold,
        model_name="fraudops-classifier",
        model_version=str(7),  # int from MlflowClient -> str in API contract
        model_stage="Production",
        feature_names=["Amount"] + [f"V{i}" for i in range(1, 29)],
    )


def _client(loader):
    app = create_app(loader=loader)
    return TestClient(app)


def _txn(amount: float) -> dict:
    payload = {"Amount": amount}
    payload.update({f"V{i}": 0.0 for i in range(1, 29)})
    return payload


def test_health_ok_when_loader_succeeds():
    with _client(lambda: _ok_artifacts()) as c:
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok", "model_loaded": True}


def test_health_degraded_when_loader_raises():
    def boom() -> ServingArtifacts:
        raise RuntimeError("registry down")
    with _client(boom) as c:
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "degraded", "model_loaded": False}


def test_metadata_returns_model_info_and_threshold():
    with _client(lambda: _ok_artifacts(threshold=0.42)) as c:
        r = c.get("/metadata")
        assert r.status_code == 200
        body = r.json()
        assert body["model_name"] == "fraudops-classifier"
        assert body["model_version"] == "7"
        assert body["model_stage"] == "Production"
        assert body["threshold"] == 0.42
        assert "Amount" in body["feature_names"]
        assert "Time" not in body["feature_names"]


def test_metadata_returns_503_when_model_failed_to_load():
    def boom() -> ServingArtifacts:
        raise RuntimeError("oops")
    with _client(boom) as c:
        r = c.get("/metadata")
        assert r.status_code == 503
        assert "oops" in r.json()["detail"]


def test_predict_returns_one_prediction_per_input_and_applies_threshold():
    # Threshold 0.5: amount=1000 -> prob 1.0 -> fraud; amount=100 -> prob 0.1 -> not.
    with _client(lambda: _ok_artifacts(threshold=0.5)) as c:
        r = c.post("/predict", json=[_txn(1000.0), _txn(100.0)])
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["threshold"] == 0.5
        assert body["model_version"] == "7"
        preds = body["predictions"]
        assert len(preds) == 2
        assert preds[0]["probability"] == pytest.approx(1.0)
        assert preds[0]["is_fraud"] is True
        assert preds[1]["probability"] == pytest.approx(0.1)
        assert preds[1]["is_fraud"] is False


def test_predict_with_empty_list_rejected_422():
    with _client(lambda: _ok_artifacts()) as c:
        r = c.post("/predict", json=[])
        assert r.status_code == 422


def test_predict_with_missing_field_rejected_422():
    bad = _txn(100.0); bad.pop("V14")
    with _client(lambda: _ok_artifacts()) as c:
        r = c.post("/predict", json=[bad])
        assert r.status_code == 422


def test_predict_with_negative_amount_rejected_422():
    bad = _txn(-1.0)
    with _client(lambda: _ok_artifacts()) as c:
        r = c.post("/predict", json=[bad])
        assert r.status_code == 422


def test_predict_returns_503_when_model_not_loaded():
    def boom() -> ServingArtifacts:
        raise RuntimeError("nope")
    with _client(boom) as c:
        r = c.post("/predict", json=[_txn(100.0)])
        assert r.status_code == 503


def test_predict_at_exact_threshold_is_classified_fraud():
    """Champion threshold is ~0.9999999 — at saturation point we must use >=."""
    with _client(lambda: _ok_artifacts(threshold=0.5)) as c:
        # Amount=500 -> probability exactly 0.5 -> should be flagged.
        r = c.post("/predict", json=[_txn(500.0)])
        preds = r.json()["predictions"]
        assert preds[0]["probability"] == pytest.approx(0.5)
        assert preds[0]["is_fraud"] is True
