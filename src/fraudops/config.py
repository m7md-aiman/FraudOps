"""Environment-driven configuration.

All paths and MLflow settings come from environment variables (loaded from .env
when present). This keeps the same code working locally and on the Azure VM —
only MLFLOW_TRACKING_URI and MLFLOW_ARTIFACT_ROOT change between environments.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    value = os.getenv(name, default)
    return value if value != "" else default


@dataclass(frozen=True)
class Config:
    mlflow_tracking_uri: str
    mlflow_artifact_root: str
    experiment_name: str
    model_name: str
    model_stage: str
    data_raw_path: Path
    data_processed_dir: Path
    train_fraction: float
    default_threshold: float
    api_host: str
    api_port: int


def load_config() -> Config:
    return Config(
        mlflow_tracking_uri=_env("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
        mlflow_artifact_root=_env("MLFLOW_ARTIFACT_ROOT", "./mlruns"),
        experiment_name=_env("MLFLOW_EXPERIMENT_NAME", "fraudops"),
        model_name=_env("MODEL_NAME", "fraudops-classifier"),
        model_stage=_env("MODEL_STAGE", "Production"),
        data_raw_path=PROJECT_ROOT / _env("DATA_RAW_PATH", "data/raw/creditcard.csv"),
        data_processed_dir=PROJECT_ROOT / _env("DATA_PROCESSED_DIR", "data/processed"),
        train_fraction=float(_env("TRAIN_FRACTION", "0.6")),
        default_threshold=float(_env("DEFAULT_THRESHOLD", "0.5")),
        api_host=_env("API_HOST", "0.0.0.0"),
        api_port=int(_env("API_PORT", "8000")),
    )


CONFIG = load_config()
