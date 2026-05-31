"""Single-run training helper used by every baseline script.

`train_one` is intentionally narrow: take a fitted-or-unfitted sklearn-style
estimator, wrap it with the shared preprocessor, fit on train, evaluate on
holdout, and log everything to MLflow. Each baseline script then becomes:

    with mlflow.start_run(run_name=...):
        train_one(estimator, train_df, holdout_df, params, model_kind)

This keeps logging consistent across LogReg, RF, LightGBM, XGBoost so the
MLflow runs comparison view is honest (same metric names, same artifact set).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve

from fraudops.config import CONFIG
from fraudops.features.transform import build_pipeline
from fraudops.training.metrics import evaluate


def _log_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, artifact_name: str) -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, colorbar=False)
    ax.set_title(artifact_name)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{artifact_name}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        mlflow.log_artifact(str(path), artifact_path="figures")


def _log_pr_curve(y_true: np.ndarray, y_score: np.ndarray, artifact_name: str) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(artifact_name); ax.grid(True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{artifact_name}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        mlflow.log_artifact(str(path), artifact_path="figures")


def train_one(
    estimator: Any,
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    params: dict[str, Any],
    model_kind: str,
    threshold: float | None = None,
    precision_target: float = 0.9,
    log_artifacts: bool = True,
) -> dict[str, float]:
    """Fit, evaluate, and log a single model run to the active MLflow run.

    `threshold` defaults to CONFIG.default_threshold. Day 5 will replace this
    with a PR-curve-tuned threshold; for baselines, 0.5 is a fair starting point.

    `log_artifacts=False` skips figures + model pickle. Hyperopt trials set this
    to keep MLflow disk usage sane — only the final winning run is re-logged
    with full artifacts.
    """
    pipeline = build_pipeline(estimator)

    y_train = train_df["Class"].to_numpy()
    y_holdout = holdout_df["Class"].to_numpy()

    pipeline.fit(train_df, y_train)
    y_score = pipeline.predict_proba(holdout_df)[:, 1]

    thr = threshold if threshold is not None else CONFIG.default_threshold
    report = evaluate(y_holdout, y_score, threshold=thr, precision_target=precision_target)
    y_pred = (y_score >= thr).astype(int)

    mlflow.log_params(params)
    mlflow.set_tags({
        "model_kind": model_kind,
        "train_rows": len(train_df),
        "holdout_rows": len(holdout_df),
        "positive_rate_train": f"{train_df['Class'].mean():.6f}",
        "positive_rate_holdout": f"{holdout_df['Class'].mean():.6f}",
    })
    mlflow.log_metrics(report.to_dict())

    if log_artifacts:
        _log_confusion_matrix(y_holdout, y_pred, f"confusion_matrix_{model_kind}")
        _log_pr_curve(y_holdout, y_score, f"pr_curve_{model_kind}")
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            input_example=train_df.head(2).drop(columns=["Class"]),
        )

    return report.to_dict()
