"""Day 5a: threshold tuning for our candidate models.

For each candidate (best_xgboost, best_lightgbm, baseline_logreg_balanced),
load the fitted pipeline from MLflow, score the same time-based holdout used
for training, and pick the operating threshold that maximizes recall subject
to precision >= 0.9.

Each candidate gets a new MLflow run "tuned_<model_kind>" with the chosen
threshold baked in. The PR-AUC is identical to the source run by construction
(threshold doesn't change ranking) — what changes is F1, precision, recall.

Picks the overall champion and tags it `champion=true` in MLflow so Day 6
registry workflow can find it.
"""

from __future__ import annotations

import sys

import mlflow
import mlflow.sklearn
import pandas as pd

from fraudops.config import CONFIG
from fraudops.training.metrics import evaluate
from fraudops.training.threshold import (
    best_threshold_for_f1,
    best_threshold_for_recall_at_precision,
)

HOLDOUT_FRACTION = 0.2
PRECISION_TARGET = 0.9

CANDIDATES = [
    ("best_xgboost", "xgb"),
    ("best_lightgbm", "lgbm"),
    ("baseline_logreg_balanced", "logreg"),
]


def _time_holdout(train_df: pd.DataFrame, holdout_fraction: float = HOLDOUT_FRACTION):
    ordered = train_df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    cutoff = int(len(ordered) * (1.0 - holdout_fraction))
    return ordered.iloc[:cutoff].copy(), ordered.iloc[cutoff:].copy()


def _find_run(client: mlflow.tracking.MlflowClient, experiment_id: str, run_name: str):
    runs = client.search_runs(
        [experiment_id],
        filter_string=f"tags.mlflow.runName = '{run_name}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError(f"no run named {run_name!r} in experiment {experiment_id}")
    return runs[0]


def main() -> int:
    train_full = pd.read_parquet(CONFIG.data_processed_dir / "train.parquet")
    _, holdout_df = _time_holdout(train_full)
    y_holdout = holdout_df["Class"].to_numpy()

    mlflow.set_tracking_uri(CONFIG.mlflow_tracking_uri)
    mlflow.set_experiment(CONFIG.experiment_name)
    client = mlflow.tracking.MlflowClient()
    exp = client.get_experiment_by_name(CONFIG.experiment_name)

    results = []
    for source_run_name, kind in CANDIDATES:
        source = _find_run(client, exp.experiment_id, source_run_name)
        model = mlflow.sklearn.load_model(f"runs:/{source.info.run_id}/model")
        y_score = model.predict_proba(holdout_df)[:, 1]

        op = best_threshold_for_recall_at_precision(y_holdout, y_score, PRECISION_TARGET)
        f1_choice = best_threshold_for_f1(y_holdout, y_score)
        # Evaluate with the chosen operating threshold so report metrics match serving.
        report = evaluate(y_holdout, y_score, threshold=op.threshold, precision_target=PRECISION_TARGET)

        with mlflow.start_run(run_name=f"tuned_{kind}"):
            mlflow.log_params({
                "source_run_id": source.info.run_id,
                "source_run_name": source_run_name,
                "selection_objective": "max_recall_at_precision_target",
                "precision_target": PRECISION_TARGET,
            })
            mlflow.set_tags({
                "model_kind": kind,
                "stage": "tuned_threshold",
            })
            mlflow.log_metrics({
                **report.to_dict(),
                "op_precision": op.precision,
                "op_recall": op.recall,
                "op_f1": op.f1,
                "f1_optimal_threshold": f1_choice.threshold,
                "f1_optimal_f1": f1_choice.f1,
            })

        results.append({
            "kind": kind, "source_run_name": source_run_name,
            "threshold": op.threshold, "precision": op.precision,
            "recall": op.recall, "f1": op.f1,
            "pr_auc": report.pr_auc,
            "f1_optimal_threshold": f1_choice.threshold,
            "f1_optimal_f1": f1_choice.f1,
        })

    print(f"\n{'model':<8s} {'PR-AUC':>7s}  {'thr':>6s} {'precision':>9s} {'recall':>7s} {'F1@op':>6s}  "
          f"{'thr_f1':>7s} {'F1_max':>7s}")
    for r in results:
        print(f"{r['kind']:<8s} {r['pr_auc']:>7.4f}  "
              f"{r['threshold']:>6.3f} {r['precision']:>9.4f} {r['recall']:>7.4f} {r['f1']:>6.4f}  "
              f"{r['f1_optimal_threshold']:>7.3f} {r['f1_optimal_f1']:>7.4f}")

    # Pick champion = highest recall@precision_target. Tie-breaker: simpler model wins.
    complexity_rank = {"logreg": 0, "lgbm": 1, "xgb": 2}
    results_sorted = sorted(results, key=lambda r: (-r["recall"], complexity_rank[r["kind"]]))
    champion = results_sorted[0]
    print(f"\nChampion (max recall@P>={PRECISION_TARGET}; simpler wins ties): tuned_{champion['kind']}")
    print(f"  threshold={champion['threshold']:.4f}  precision={champion['precision']:.4f}  "
          f"recall={champion['recall']:.4f}")

    # Tag the champion run for Day 6.
    champion_runs = client.search_runs(
        [exp.experiment_id],
        filter_string=f"tags.mlflow.runName = 'tuned_{champion['kind']}'",
        order_by=["attributes.start_time DESC"], max_results=1,
    )
    client.set_tag(champion_runs[0].info.run_id, "champion", "true")
    print(f"  tagged run {champion_runs[0].info.run_id[:8]} champion=true")
    return 0


if __name__ == "__main__":
    sys.exit(main())
