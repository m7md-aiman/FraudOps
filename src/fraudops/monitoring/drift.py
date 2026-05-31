"""Evidently-based drift + performance reports.

Two report flavors:

  build_data_drift_report(reference, current, features)
      KS test by default on each numerical feature; surfaces per-feature
      drift_score, drift_detected, and an overall drift_share.

  build_classification_report(reference, current)
      Confusion matrix + classification-quality metrics (precision/recall/
      F1) computed on `current` vs reference for visual comparison in HTML.

Both return an evidently Report; .save_html(path) renders, .as_dict() yields
a JSON-able structure we then drill into via summarize_data_drift() to extract
the few headline numbers we log to MLflow.

We use Evidently 0.4.30 (last stable before their 0.5 API redesign) — pinned
in requirements.txt for reproducibility.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import ClassificationPreset, DataDriftPreset
from evidently.report import Report


def build_data_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numerical_features: list[str],
) -> Report:
    cm = ColumnMapping(numerical_features=numerical_features)
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current, column_mapping=cm)
    return report


def build_classification_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    target_col: str = "Class",
    prediction_col: str = "y_pred",
) -> Report:
    cm = ColumnMapping(target=target_col, prediction=prediction_col)
    report = Report(metrics=[ClassificationPreset()])
    report.run(reference_data=reference, current_data=current, column_mapping=cm)
    return report


def summarize_data_drift(report: Report) -> dict[str, Any]:
    """Pull the headline numbers out of Evidently's nested as_dict() shape."""
    d = report.as_dict()
    # DataDriftPreset emits two top-level metrics: DatasetDriftMetric and DataDriftTable.
    summary: dict[str, Any] = {}
    for m in d.get("metrics", []):
        name = m.get("metric")
        result = m.get("result", {})
        if name == "DatasetDriftMetric":
            summary["n_features"] = result.get("number_of_columns")
            summary["n_drifted_features"] = result.get("number_of_drifted_columns")
            summary["share_drifted_features"] = result.get("share_of_drifted_columns")
            summary["dataset_drift"] = bool(result.get("dataset_drift"))
        elif name == "DataDriftTable":
            per_feature: dict[str, dict[str, Any]] = {}
            for feat, info in result.get("drift_by_columns", {}).items():
                per_feature[feat] = {
                    "drift_detected": bool(info.get("drift_detected")),
                    "drift_score": float(info.get("drift_score", 0.0)),
                    "stattest_name": info.get("stattest_name"),
                }
            summary["per_feature"] = per_feature
    return summary
