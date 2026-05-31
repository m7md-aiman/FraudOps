"""Day 9: train v2 on stream data, compare with v1, promote v2 -> Production.

Workflow (single script so the full drift-response is one atomic story):

  1. Train v2 LogReg (champion config) on first 80% of stream by Time.
  2. Load v1 from the Registry (currently @ Production).
  3. Score the held-out 20% of stream with BOTH v1 and v2.
  4. Compare PR-AUC and recall@P>=0.9. Print side-by-side.
  5. Tune v2's threshold on the same holdout.
  6. Log v2 to MLflow as a full run with figures + fitted model + threshold.
  7. Register v2, walk None -> Staging -> Production. archive_existing=True
     causes v1 to drop to Archived automatically — exactly the brief workflow.
  8. Verify v2 is now Production and v1 is Archived. Print registry state.

If v2 does NOT beat v1 on PR-AUC on the holdout we still promote it for the
demo (the brief mandates the version transition workflow). The report will
honestly note whether the new model was an improvement or a wash.
"""

from __future__ import annotations

import sys

import mlflow
import mlflow.sklearn
import pandas as pd

from fraudops.config import CONFIG
from fraudops.features.transform import build_pipeline
from fraudops.monitoring.retrain_v2 import champion_estimator, stream_time_split
from fraudops.registry.promote import (
    get_production_version,
    register_champion,
    transition,
)
from fraudops.training.baseline import _log_confusion_matrix, _log_pr_curve
from fraudops.training.metrics import evaluate
from fraudops.training.threshold import best_threshold_for_recall_at_precision

PRECISION_TARGET = 0.9


def main() -> int:
    mlflow.set_tracking_uri(CONFIG.mlflow_tracking_uri)
    mlflow.set_experiment(CONFIG.experiment_name)
    client = mlflow.tracking.MlflowClient()

    # ---- 1. Build v2 ------------------------------------------------------
    stream = pd.read_parquet(CONFIG.data_processed_dir / "stream.parquet")
    train_v2, holdout = stream_time_split(stream, train_fraction=0.8)
    y_train_v2 = train_v2["Class"].to_numpy()
    y_holdout = holdout["Class"].to_numpy()
    print(f"v2 training data:  {len(train_v2):>7,} rows  "
          f"({int(y_train_v2.sum())} positives)")
    print(f"v2/v1 holdout:     {len(holdout):>7,} rows  "
          f"({int(y_holdout.sum())} positives)")

    pipeline_v2 = build_pipeline(champion_estimator())
    pipeline_v2.fit(train_v2, y_train_v2)
    y_score_v2 = pipeline_v2.predict_proba(holdout)[:, 1]

    # ---- 2. Compare against v1 (current Production) ----------------------
    prod_before = get_production_version(client, CONFIG.model_name)
    if prod_before is None:
        raise RuntimeError("no Production version found; run scripts/06_register_champion.py first")
    v1_model = mlflow.sklearn.load_model(f"models:/{CONFIG.model_name}/Production")
    y_score_v1 = v1_model.predict_proba(holdout)[:, 1]

    # Re-tune thresholds on this holdout for fair comparison (each model gets
    # its best operating point; otherwise v1 is judged at v1-era threshold
    # against a v2-era distribution).
    op_v1 = best_threshold_for_recall_at_precision(y_holdout, y_score_v1, PRECISION_TARGET)
    op_v2 = best_threshold_for_recall_at_precision(y_holdout, y_score_v2, PRECISION_TARGET)
    rep_v1 = evaluate(y_holdout, y_score_v1, op_v1.threshold, PRECISION_TARGET)
    rep_v2 = evaluate(y_holdout, y_score_v2, op_v2.threshold, PRECISION_TARGET)

    print(f"\n{'':<3s} {'PR-AUC':>7s} {'ROC-AUC':>8s} {'op_thr':>7s} {'precision':>9s} {'recall':>7s} {'F1':>6s}")
    print(f"v1  {rep_v1.pr_auc:>7.4f} {rep_v1.roc_auc:>8.4f} {op_v1.threshold:>7.4f} "
          f"{op_v1.precision:>9.4f} {op_v1.recall:>7.4f} {op_v1.f1:>6.4f}")
    print(f"v2  {rep_v2.pr_auc:>7.4f} {rep_v2.roc_auc:>8.4f} {op_v2.threshold:>7.4f} "
          f"{op_v2.precision:>9.4f} {op_v2.recall:>7.4f} {op_v2.f1:>6.4f}")
    v2_wins = rep_v2.pr_auc >= rep_v1.pr_auc
    print(f"\nv2 {'beats' if v2_wins else 'does NOT beat'} v1 on PR-AUC "
          f"(delta = {rep_v2.pr_auc - rep_v1.pr_auc:+.4f})")

    # ---- 3. Log v2 as an MLflow run with full artifacts ------------------
    y_pred_v2 = (y_score_v2 >= op_v2.threshold).astype(int)
    with mlflow.start_run(run_name="v2_retrain_on_stream") as run_v2:
        mlflow.log_params({
            **{k: str(v) for k, v in {"penalty": "l2", "C": 1.0,
                                       "class_weight": "balanced",
                                       "max_iter": 2000, "solver": "lbfgs"}.items()},
            "algorithm": "logistic_regression",
            "trained_on": "stream_first_80pct",
            "n_train_rows": len(train_v2),
            "n_train_positives": int(y_train_v2.sum()),
            "compared_against_v1": prod_before.version,
        })
        mlflow.set_tags({
            "model_kind": "logreg",
            "phase": "v2_drift_response",
            "v2_beats_v1_pr_auc": str(v2_wins),
        })
        mlflow.log_metrics({
            **rep_v2.to_dict(),
            "v1_pr_auc_on_same_holdout": rep_v1.pr_auc,
            "v1_recall_at_p_on_same_holdout": op_v1.recall,
        })
        _log_confusion_matrix(y_holdout, y_pred_v2, "confusion_matrix_v2")
        _log_pr_curve(y_holdout, y_score_v2, "pr_curve_v2")
        mlflow.sklearn.log_model(
            sk_model=pipeline_v2, artifact_path="model",
            input_example=train_v2.head(2).drop(columns=["Class"]),
        )

    # ---- 4. Register + walk stages ---------------------------------------
    reg = register_champion(
        client=client,
        model_run_id=run_v2.info.run_id,
        model_name=CONFIG.model_name,
        threshold=op_v2.threshold,
        champion_run_id=run_v2.info.run_id,  # v2 is its own champion this time
    )
    transition(client, CONFIG.model_name, reg.version, "Staging", archive_existing=False)
    transition(client, CONFIG.model_name, reg.version, "Production", archive_existing=True)
    print(f"\nregistered v{reg.version}, walked None -> Staging -> Production")

    # ---- 5. Verify registry state after promotion ------------------------
    prod_after = get_production_version(client, CONFIG.model_name)
    archived = client.search_model_versions(f"name = '{CONFIG.model_name}'")
    print(f"\nregistry state:")
    for mv in sorted(archived, key=lambda m: int(m.version)):
        marker = " <-- Production" if mv.version == prod_after.version else ""
        print(f"  v{mv.version}  {mv.current_stage}{marker}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
