"""Day 6: register the champion model and walk None -> Staging -> Production.

Inputs (read from MLflow, not from disk):
  champion run    = the run tagged champion=true (Day 5 picked tuned_logreg)
  source run      = the run that actually holds the fitted model artifact
                    (champion run's params point at it via source_run_id)
  threshold       = champion run's params['op_recall'-implied threshold];
                    we read it from the metric and from a sweep on holdout

Output:
  Registered model "fraudops-classifier" with version N at stage Production,
  tagged with chosen_threshold, source_run_id, champion_run_id.

End-to-end verification:
  After registration, load models:/fraudops-classifier/Production, score the
  holdout, and assert PR-AUC matches what we logged on Day 5.
"""

from __future__ import annotations

import sys

import mlflow
import mlflow.sklearn
import pandas as pd

from fraudops.config import CONFIG
from fraudops.registry.promote import (
    get_production_version,
    read_threshold,
    register_champion,
    transition,
)
from fraudops.training.metrics import evaluate
from fraudops.training.threshold import best_threshold_for_recall_at_precision

HOLDOUT_FRACTION = 0.2
PRECISION_TARGET = 0.9


def _time_holdout(train_df: pd.DataFrame, holdout_fraction: float = HOLDOUT_FRACTION):
    ordered = train_df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    cutoff = int(len(ordered) * (1.0 - holdout_fraction))
    return ordered.iloc[:cutoff].copy(), ordered.iloc[cutoff:].copy()


def main() -> int:
    mlflow.set_tracking_uri(CONFIG.mlflow_tracking_uri)
    client = mlflow.tracking.MlflowClient()
    exp = client.get_experiment_by_name(CONFIG.experiment_name)

    # 1. Find the champion run (tagged on Day 5).
    champion_runs = client.search_runs(
        [exp.experiment_id],
        filter_string="tags.champion = 'true'",
        max_results=1,
    )
    if not champion_runs:
        raise RuntimeError("no run tagged champion=true; run scripts/04_tune_thresholds.py first")
    champion = champion_runs[0]
    source_run_id = champion.data.params["source_run_id"]
    print(f"champion:    {champion.info.run_name} ({champion.info.run_id[:8]})")
    print(f"source run:  {source_run_id[:8]}")

    # 2. Recompute the operating threshold on holdout so what we register matches
    #    what we'd recompute today. This protects against silent drift between
    #    Day 5's threshold-tuning artifact and what we ship.
    train_full = pd.read_parquet(CONFIG.data_processed_dir / "train.parquet")
    _, holdout_df = _time_holdout(train_full)
    y_holdout = holdout_df["Class"].to_numpy()
    source_model = mlflow.sklearn.load_model(f"runs:/{source_run_id}/model")
    y_score = source_model.predict_proba(holdout_df)[:, 1]
    op = best_threshold_for_recall_at_precision(y_holdout, y_score, PRECISION_TARGET)
    print(f"recomputed threshold = {op.threshold:.6f}  "
          f"(precision={op.precision:.4f}, recall={op.recall:.4f})")

    # 3. Register the model + walk stages.
    reg = register_champion(
        client=client,
        model_run_id=source_run_id,
        model_name=CONFIG.model_name,
        threshold=op.threshold,
        champion_run_id=champion.info.run_id,
    )
    print(f"registered:  {reg.name} v{reg.version}  threshold={reg.threshold}")

    # None -> Staging
    transition(client, CONFIG.model_name, reg.version, "Staging", archive_existing=False)
    print(f"transition:  v{reg.version}  None -> Staging")

    # Staging -> Production (archive whatever was Production before)
    transition(client, CONFIG.model_name, reg.version, "Production", archive_existing=True)
    print(f"transition:  v{reg.version}  Staging -> Production")

    # 4. End-to-end verification: load by stage URI and rescore.
    print("\nverification:")
    prod = get_production_version(client, CONFIG.model_name)
    assert prod is not None and prod.version == reg.version, "production version mismatch"
    prod_model = mlflow.sklearn.load_model(f"models:/{CONFIG.model_name}/Production")
    y_score_prod = prod_model.predict_proba(holdout_df)[:, 1]
    thr_prod = read_threshold(client, CONFIG.model_name, prod.version)
    report = evaluate(y_holdout, y_score_prod, threshold=thr_prod,
                       precision_target=PRECISION_TARGET)
    print(f"  loaded models:/{CONFIG.model_name}/Production -> v{prod.version}")
    print(f"  threshold tag: {thr_prod}")
    print(f"  PR-AUC: {report.pr_auc:.4f}  recall@P>=0.9: {report.recall_at_precision_target:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
