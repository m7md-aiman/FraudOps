"""Day 3 baselines: Random Forest, LightGBM, XGBoost.

All three reuse train_one() and the same time-based holdout as Day 2, so the
MLflow runs comparison view is honest — same metric names, same holdout, same
artifact set. Differences are just the algorithm + its hyperparameters.

Imbalance handling per algorithm (deliberate, defensible choices):
- RandomForest: class_weight='balanced_subsample' — reweights per bootstrap.
- LightGBM:    scale_pos_weight + boost_from_average=False + min_child_samples=1.
  First two attempts (is_unbalance=True; then scale_pos_weight alone) both
  produced PR-AUC ~0.03 despite ROC-AUC ~0.9. Root cause: with 0.18% positives
  the default boost_from_average=True initializes log-odds at ~-6, and any
  positive-class reweighting then blows up the gradient updates. Disabling
  boost_from_average + allowing 1-sample leaves recovers PR-AUC ~0.76.
- XGBoost: scale_pos_weight = neg_count / pos_count — XGBoost's standard knob.
  We compute this from training data rather than hard-coding so the value
  stays correct if we ever change the split fraction.
"""

from __future__ import annotations

import sys

import mlflow
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from fraudops.config import CONFIG
from fraudops.training.baseline import train_one

HOLDOUT_FRACTION = 0.2
RANDOM_STATE = 42


def _time_holdout(train_df: pd.DataFrame, holdout_fraction: float = HOLDOUT_FRACTION):
    ordered = train_df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    cutoff = int(len(ordered) * (1.0 - holdout_fraction))
    return ordered.iloc[:cutoff].copy(), ordered.iloc[cutoff:].copy()


def _run_rf(train_df, holdout_df):
    params = dict(
        algorithm="random_forest",
        n_estimators=200, max_depth=None, min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        holdout_fraction=HOLDOUT_FRACTION, holdout_split_kind="time_based",
    )
    estimator = RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        class_weight=params["class_weight"],
        n_jobs=-1, random_state=RANDOM_STATE,
    )
    with mlflow.start_run(run_name="baseline_random_forest"):
        return train_one(estimator, train_df, holdout_df, params, model_kind="rf")


def _run_lgbm(train_df, holdout_df):
    n_pos = int(train_df["Class"].sum())
    n_neg = len(train_df) - n_pos
    scale_pos_weight = n_neg / max(n_pos, 1)

    params = dict(
        algorithm="lightgbm",
        n_estimators=400, learning_rate=0.05, num_leaves=63,
        min_child_samples=1, subsample=0.9, colsample_bytree=0.9,
        scale_pos_weight=round(scale_pos_weight, 2),
        boost_from_average=False,
        random_state=RANDOM_STATE,
        holdout_fraction=HOLDOUT_FRACTION, holdout_split_kind="time_based",
    )
    estimator = LGBMClassifier(
        n_estimators=params["n_estimators"],
        learning_rate=params["learning_rate"],
        num_leaves=params["num_leaves"],
        min_child_samples=params["min_child_samples"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        scale_pos_weight=scale_pos_weight,
        boost_from_average=False,
        n_jobs=-1, random_state=RANDOM_STATE, verbosity=-1,
    )
    with mlflow.start_run(run_name="baseline_lightgbm"):
        return train_one(estimator, train_df, holdout_df, params, model_kind="lgbm")


def _run_xgb(train_df, holdout_df):
    n_pos = int(train_df["Class"].sum())
    n_neg = len(train_df) - n_pos
    scale_pos_weight = n_neg / max(n_pos, 1)  # XGBoost's canonical imbalance knob

    params = dict(
        algorithm="xgboost",
        n_estimators=400, learning_rate=0.05, max_depth=6,
        subsample=0.9, colsample_bytree=0.9,
        scale_pos_weight=round(scale_pos_weight, 2),
        eval_metric="aucpr", random_state=RANDOM_STATE,
        holdout_fraction=HOLDOUT_FRACTION, holdout_split_kind="time_based",
    )
    estimator = XGBClassifier(
        n_estimators=params["n_estimators"],
        learning_rate=params["learning_rate"],
        max_depth=params["max_depth"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr", tree_method="hist",
        n_jobs=-1, random_state=RANDOM_STATE, verbosity=0,
    )
    with mlflow.start_run(run_name="baseline_xgboost"):
        return train_one(estimator, train_df, holdout_df, params, model_kind="xgb")


def main() -> int:
    train_full = pd.read_parquet(CONFIG.data_processed_dir / "train.parquet")
    train_df, holdout_df = _time_holdout(train_full)

    mlflow.set_tracking_uri(CONFIG.mlflow_tracking_uri)
    mlflow.set_experiment(CONFIG.experiment_name)

    print(f"train: {len(train_df):,}  holdout: {len(holdout_df):,}")
    print(f"holdout positives: {int(holdout_df['Class'].sum())} "
          f"({holdout_df['Class'].mean():.4%})\n")

    results = {
        "random_forest": _run_rf(train_df, holdout_df),
        "lightgbm":      _run_lgbm(train_df, holdout_df),
        "xgboost":       _run_xgb(train_df, holdout_df),
    }

    print(f"\n{'model':<16s} {'PR-AUC':>8s} {'ROC-AUC':>8s} {'recall@P>=0.9':>14s} {'F1@0.5':>8s}")
    for name, r in results.items():
        print(f"{name:<16s} {r['pr_auc']:>8.4f} {r['roc_auc']:>8.4f} "
              f"{r['recall_at_precision_target']:>14.4f} {r['f1_at_threshold']:>8.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
