"""Day 4: Hyperopt tuning for LightGBM and XGBoost.

Structure in MLflow:
  parent run: hyperopt_lightgbm        <-- holds best_pr_auc, best_params, search summary
    child: trial_001 ... trial_030     <-- one nested run per evaluation
  parent run: hyperopt_xgboost
    child: trial_001 ... trial_030
  final run: best_lightgbm              <-- best params re-fit with full artifacts (model.pkl etc.)
  final run: best_xgboost               <-- same

Trials skip artifact logging to keep MLflow disk usage in check; only the two
"best_*" runs carry the full pickled pipeline + figures.

Best params are also persisted to data/processed/best_params.json so Day 5
(threshold tuning + SMOTE comparison) can load them without going through MLflow.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from hyperopt import STATUS_OK, Trials, fmin, space_eval, tpe

from fraudops.config import CONFIG
from fraudops.training.baseline import train_one
from fraudops.training.tune import build_lgbm, build_xgb, lgbm_space, xgb_space

HOLDOUT_FRACTION = 0.2
MAX_EVALS = 30
HYPEROPT_SEED = 42


def _time_holdout(train_df: pd.DataFrame, holdout_fraction: float = HOLDOUT_FRACTION):
    ordered = train_df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    cutoff = int(len(ordered) * (1.0 - holdout_fraction))
    return ordered.iloc[:cutoff].copy(), ordered.iloc[cutoff:].copy()


def _objective_for(builder, train_df, holdout_df, model_kind):
    trial_counter = {"n": 0}

    def objective(params: dict[str, Any]) -> dict[str, Any]:
        trial_counter["n"] += 1
        estimator, logged = builder(params, train_df)
        run_name = f"trial_{trial_counter['n']:03d}"
        with mlflow.start_run(run_name=run_name, nested=True):
            report = train_one(
                estimator=estimator,
                train_df=train_df,
                holdout_df=holdout_df,
                params=logged,
                model_kind=model_kind,
                log_artifacts=False,    # keep trial runs cheap
            )
        return {"loss": -report["pr_auc"], "status": STATUS_OK, "report": report}

    return objective


def _tune(model_kind: str, space, builder, train_df, holdout_df) -> dict[str, Any]:
    parent_name = f"hyperopt_{model_kind}"
    with mlflow.start_run(run_name=parent_name) as parent:
        mlflow.log_params({
            "tuner": "hyperopt_tpe",
            "max_evals": MAX_EVALS,
            "tuner_seed": HYPEROPT_SEED,
            "tuning_metric": "pr_auc",
        })
        trials = Trials()
        fmin(
            fn=_objective_for(builder, train_df, holdout_df, model_kind),
            space=space,
            algo=tpe.suggest,
            max_evals=MAX_EVALS,
            trials=trials,
            rstate=np.random.default_rng(HYPEROPT_SEED),
            show_progressbar=False,
        )

        # space_eval converts the integer-coded hyperopt result back to the
        # actual sampled values (so we can rebuild the estimator below).
        best_params = space_eval(space, {k: v[0] for k, v in trials.best_trial["misc"]["vals"].items()})
        best_pr_auc = -trials.best_trial["result"]["loss"]

        mlflow.log_metric("best_pr_auc", best_pr_auc)
        mlflow.log_dict(
            {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
             for k, v in best_params.items()},
            "best_params.json",
        )
        print(f"[{model_kind}] best PR-AUC after {MAX_EVALS} trials = {best_pr_auc:.4f}")
        return {
            "model_kind": model_kind,
            "best_params": best_params,
            "best_pr_auc": best_pr_auc,
            "parent_run_id": parent.info.run_id,
        }


def _refit_best(result, train_df, holdout_df, builder):
    """Re-train the best config in its own clean MLflow run with full artifacts."""
    estimator, logged = builder(result["best_params"], train_df)
    logged["source"] = f"refit_of_{result['parent_run_id']}"
    with mlflow.start_run(run_name=f"best_{result['model_kind']}"):
        report = train_one(
            estimator=estimator,
            train_df=train_df,
            holdout_df=holdout_df,
            params=logged,
            model_kind=result["model_kind"],
            log_artifacts=True,
        )
    return report


def _save_best_params(results: dict[str, dict]) -> Path:
    path = CONFIG.data_processed_dir / "best_params.json"
    serializable = {
        kind: {
            "best_pr_auc": r["best_pr_auc"],
            "parent_run_id": r["parent_run_id"],
            "params": {k: (int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, (np.floating,)) else v)
                       for k, v in r["best_params"].items()},
        }
        for kind, r in results.items()
    }
    path.write_text(json.dumps(serializable, indent=2))
    return path


def main() -> int:
    train_full = pd.read_parquet(CONFIG.data_processed_dir / "train.parquet")
    train_df, holdout_df = _time_holdout(train_full)
    print(f"train: {len(train_df):,}  holdout: {len(holdout_df):,}  "
          f"holdout positives: {int(holdout_df['Class'].sum())}")

    mlflow.set_tracking_uri(CONFIG.mlflow_tracking_uri)
    mlflow.set_experiment(CONFIG.experiment_name)

    results: dict[str, dict] = {}
    for kind, space, builder in [
        ("lightgbm", lgbm_space(), build_lgbm),
        ("xgboost", xgb_space(), build_xgb),
    ]:
        results[kind] = _tune(kind, space, builder, train_df, holdout_df)

    # Re-fit best of each with full artifact logging (so Day 6 registry can pick one).
    print("\nRe-fitting best configurations with full artifacts...")
    for kind, builder in [("lightgbm", build_lgbm), ("xgboost", build_xgb)]:
        report = _refit_best(results[kind], train_df, holdout_df, builder)
        print(f"  best_{kind:<8s}  PR-AUC={report['pr_auc']:.4f}  "
              f"recall@P>=0.9={report['recall_at_precision_target']:.4f}")

    path = _save_best_params(results)
    print(f"\nbest_params.json -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
