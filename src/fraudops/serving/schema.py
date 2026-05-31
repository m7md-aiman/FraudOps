"""Pydantic request/response schema for the prediction API.

We expose exactly the columns the model was trained on (V1..V28, Amount).
`Time` is intentionally excluded — it's a snapshot offset, not a real timestamp,
so a production caller wouldn't have a meaningful value to pass.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, RootModel


class Transaction(BaseModel):
    Amount: float = Field(ge=0, description="Transaction amount.")
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float
    V8: float; V9: float; V10: float; V11: float; V12: float; V13: float; V14: float
    V15: float; V16: float; V17: float; V18: float; V19: float; V20: float; V21: float
    V22: float; V23: float; V24: float; V25: float; V26: float; V27: float; V28: float


class PredictBatchRequest(RootModel[list[Transaction]]):
    """Accept either a single transaction or a list; serving normalizes to a list."""


class Prediction(BaseModel):
    probability: float = Field(ge=0, le=1, description="Predicted fraud probability.")
    is_fraud: bool = Field(description="Decision at the registered threshold.")


class PredictResponse(BaseModel):
    model_name: str
    model_version: str
    threshold: float
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class MetadataResponse(BaseModel):
    model_name: str
    model_version: str
    model_stage: str
    threshold: float
    feature_names: list[str]
