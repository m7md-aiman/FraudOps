"""Day 5b: SMOTE vs scale_pos_weight, head-to-head on XGBoost.

We're already serving XGBoost-with-scale_pos_weight. SMOTE oversamples the
minority class by interpolating between near neighbors — a different lever
on the same imbalance problem. Question: does it beat the simpler weighting?

We log SMOTE as its own MLflow run "smote_xgboost" and compare to best_xgboost
(same hyperparameters except scale_pos_weight is OFF when SMOTE is ON, to keep
the two imbalance corrections from compounding).

Defensible expectation (and the going-in hypothesis): for this dataset SMOTE
will NOT clearly beat scale_pos_weight. SMOTE creates synthetic samples in
feature space, which on PCA-anonymized features means interpolating points
that may not correspond to realistic transactions. scale_pos_weight changes
the loss surface without inventing data. If results are within ~0.005 PR-AUC
we keep scale_pos_weight on viva-defensibility grounds.

The holdout used here is exactly the time-based 80/20 split from train.parquet
— same one Day 2-4 used.
"""

from __future__ import annotations

import json
import sys

import mlflow
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

from fraudops.config import CONFIG
from fraudops.features.transform import FEATURE_COLUMNS, build_preprocessor
from fraudops.training.baseline import _log_confusion_matrix, _log_pr_curve
from fraudops.training.metrics import evaluate

HOLDOUT_FRACTION = 0.2
RANDOM_STATE = 42
PRECISION_TARGET = 0.9


def _time_holdout(train_df: pd.DataFrame, holdout_fraction: float = HOLDOUT_FRACTION):
    ordered = train_df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    cutoff = int(len(ordered) * (1.0 - holdout_fraction))
    return ordered.iloc[:cutoff].copy(), ordered.iloc[cutoff:].copy()


def main() -> int:
    train_full = pd.read_parquet(CONFIG.data_processed_dir / "train.parquet")
    train_df, holdout_df = _time_holdout(train_full)
    y_train = train_df["Class"].to_numpy()
    y_holdout = holdout_df["Class"].to_numpy()

    best = json.loads((CONFIG.data_processed_dir / "best_params.json").read_text())["xgboost"]["params"]

    estimator = XGBClassifier(
        learning_rate=float(best["learning_rate"]),
        max_depth=int(best["max_depth"]),
        n_estimators=int(best["n_estimators"]),
        min_child_weight=int(best["min_child_weight"]),
        subsample=float(best["subsample"]),
        colsample_bytree=float(best["colsample_bytree"]),
        reg_lambda=float(best["reg_lambda"]),
        # scale_pos_weight intentionally NOT set — SMOTE is the imbalance lever here.
        eval_metric="aucpr", tree_method="hist",
        n_jobs=-1, random_state=RANDOM_STATE, verbosity=0,
    )

    # imblearn pipeline applies SMOTE during fit only; predict_proba goes through
    # preprocessor -> model with no synthetic resampling, as intended.
    pipeline = ImbPipeline(steps=[
        ("pre", build_preprocessor()),
        ("smote", SMOTE(sampling_strategy=0.1, k_neighbors=5, random_state=RANDOM_STATE)),
        ("model", estimator),
    ])

    pipeline.fit(train_df, y_train)
    y_score = pipeline.predict_proba(holdout_df)[:, 1]
    report = evaluate(y_holdout, y_score, threshold=CONFIG.default_threshold,
                       precision_target=PRECISION_TARGET)
    y_pred = (y_score >= CONFIG.default_threshold).astype(int)

    mlflow.set_tracking_uri(CONFIG.mlflow_tracking_uri)
    mlflow.set_experiment(CONFIG.experiment_name)
    with mlflow.start_run(run_name="smote_xgboost"):
        mlflow.log_params({
            **{k: best[k] for k in best},
            "algorithm": "xgboost",
            "imbalance_strategy": "smote",
            "smote_sampling_strategy": 0.1,
            "smote_k_neighbors": 5,
            "scale_pos_weight": "OFF",
        })
        mlflow.set_tags({"model_kind": "xgb", "imbalance_strategy": "smote"})
        mlflow.log_metrics(report.to_dict())
        _log_confusion_matrix(y_holdout, y_pred, "confusion_matrix_smote_xgb")
        _log_pr_curve(y_holdout, y_score, "pr_curve_smote_xgb")
        mlflow.sklearn.log_model(
            sk_model=pipeline, artifact_path="model",
            input_example=train_df.head(2).drop(columns=["Class"]),
        )

    print("smote_xgboost results (vs best_xgboost = scale_pos_weight):")
    for k, v in report.to_dict().items():
        print(f"  {k:>30s}: {v:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
