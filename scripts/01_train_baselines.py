"""Day 2 baseline: Logistic Regression with class_weight='balanced'.

We use a *time-based holdout* from the training half, not a random one, for the
same reason we used a chronological train/stream split: random splits leak
future transactions into evaluation and overstate generalization.

The holdout is the last 20% of train.parquet ordered by Time. The streaming
half (stream.parquet) is kept untouched for Day 8 drift work.
"""

from __future__ import annotations

import sys

import mlflow
import pandas as pd
from sklearn.linear_model import LogisticRegression

from fraudops.config import CONFIG
from fraudops.training.baseline import train_one

HOLDOUT_FRACTION = 0.2


def _time_holdout(train_df: pd.DataFrame, holdout_fraction: float = HOLDOUT_FRACTION):
    ordered = train_df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    cutoff = int(len(ordered) * (1.0 - holdout_fraction))
    return ordered.iloc[:cutoff].copy(), ordered.iloc[cutoff:].copy()


def main() -> int:
    train_full = pd.read_parquet(CONFIG.data_processed_dir / "train.parquet")
    train_df, holdout_df = _time_holdout(train_full)

    mlflow.set_tracking_uri(CONFIG.mlflow_tracking_uri)
    mlflow.set_experiment(CONFIG.experiment_name)

    estimator = LogisticRegression(
        penalty="l2",
        C=1.0,
        class_weight="balanced",   # cheap-but-effective imbalance fix; SMOTE on Day 5
        max_iter=2000,
        solver="lbfgs",
        n_jobs=-1,
        random_state=42,
    )
    params = {
        "algorithm": "logistic_regression",
        "penalty": "l2", "C": 1.0,
        "class_weight": "balanced",
        "max_iter": 2000, "solver": "lbfgs",
        "holdout_fraction": HOLDOUT_FRACTION,
        "holdout_split_kind": "time_based",
    }

    with mlflow.start_run(run_name="baseline_logreg_balanced"):
        report = train_one(
            estimator=estimator,
            train_df=train_df,
            holdout_df=holdout_df,
            params=params,
            model_kind="logreg",
        )

    print("LogReg baseline metrics:")
    for k, v in report.items():
        print(f"  {k:>30s}: {v:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
