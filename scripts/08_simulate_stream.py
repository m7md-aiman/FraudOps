"""Day 8a: replay stream.parquet through the Production model in time windows.

What "streaming" means here: stream.parquet is the second 40% of the dataset
by Time, untouched by Day 2-5. We split it into N time-ordered windows
("hours" in fraud-team language) and score each one. The result is exactly
what a production drift dashboard would consume: per-window predictions,
true labels, and the operating decision at the registered threshold.

Per-window metrics (PR-AUC, recall@precision>=0.9, precision, recall,
positive_rate, n_predicted_positive) are logged to a single MLflow run
"drift_monitoring" with step=window_idx so they plot as a line over time.

Output: data/processed/scored_stream.parquet — consumed by 09_drift_report.py.

We score in-process via the same loader the FastAPI app uses. The simulator
is a *flow* demo, not a load test of the HTTP layer.
"""

from __future__ import annotations

import sys

import mlflow
import numpy as np
import pandas as pd

from fraudops.config import CONFIG
from fraudops.serving.api import load_from_registry
from fraudops.training.metrics import evaluate

N_WINDOWS = 4
PRECISION_TARGET = 0.9


def _time_windows(stream: pd.DataFrame, n: int) -> list[pd.DataFrame]:
    """Split stream into n equal-Time windows, in chronological order."""
    ordered = stream.sort_values("Time", kind="mergesort").reset_index(drop=True)
    t_min, t_max = ordered["Time"].min(), ordered["Time"].max()
    edges = np.linspace(t_min, t_max, n + 1)
    windows: list[pd.DataFrame] = []
    for i in range(n):
        lo, hi = edges[i], edges[i + 1]
        # Inclusive low, inclusive high for the last bucket.
        if i == n - 1:
            mask = (ordered["Time"] >= lo) & (ordered["Time"] <= hi)
        else:
            mask = (ordered["Time"] >= lo) & (ordered["Time"] < hi)
        windows.append(ordered.loc[mask].copy().assign(window_idx=i))
    return windows


def main() -> int:
    artifacts = load_from_registry()
    print(f"loaded {artifacts.model_name} v{artifacts.model_version} "
          f"@ {artifacts.model_stage}  threshold={artifacts.threshold:.6f}")

    stream = pd.read_parquet(CONFIG.data_processed_dir / "stream.parquet")
    windows = _time_windows(stream, N_WINDOWS)

    mlflow.set_tracking_uri(CONFIG.mlflow_tracking_uri)
    mlflow.set_experiment(CONFIG.experiment_name)

    all_scored: list[pd.DataFrame] = []
    with mlflow.start_run(run_name="drift_monitoring") as run:
        mlflow.log_params({
            "n_windows": N_WINDOWS,
            "model_name": artifacts.model_name,
            "model_version": artifacts.model_version,
            "threshold": artifacts.threshold,
            "precision_target": PRECISION_TARGET,
        })
        mlflow.set_tags({"phase": "monitoring"})

        print(f"\n{'win':>3s} {'rows':>7s} {'pos':>4s} {'pos_rate':>9s}  "
              f"{'PR-AUC':>7s} {'recall@P>=.9':>13s}  {'flagged':>7s}")
        for w in windows:
            y_true = w["Class"].to_numpy()
            y_score = artifacts.model.predict_proba(w)[:, 1]
            y_pred = (y_score >= artifacts.threshold).astype(int)

            report = evaluate(y_true, y_score, threshold=artifacts.threshold,
                              precision_target=PRECISION_TARGET)
            pos_rate = float(y_true.mean())
            n_flagged = int(y_pred.sum())

            idx = int(w["window_idx"].iloc[0])
            mlflow.log_metrics({
                "window_pr_auc": report.pr_auc,
                "window_roc_auc": report.roc_auc,
                "window_recall_at_precision": report.recall_at_precision_target,
                "window_positive_rate": pos_rate,
                "window_n_flagged": n_flagged,
                "window_rows": len(w),
            }, step=idx)

            print(f"{idx:>3d} {len(w):>7,d} {int(y_true.sum()):>4d} "
                  f"{pos_rate:>9.4%}  {report.pr_auc:>7.4f} "
                  f"{report.recall_at_precision_target:>13.4f}  {n_flagged:>7d}")

            all_scored.append(w.assign(y_score=y_score, y_pred=y_pred))

        scored = pd.concat(all_scored, ignore_index=True)
        out_path = CONFIG.data_processed_dir / "scored_stream.parquet"
        scored.to_parquet(out_path, index=False)
        print(f"\nscored stream -> {out_path}")
        print(f"mlflow run    -> {run.info.run_id[:8]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
