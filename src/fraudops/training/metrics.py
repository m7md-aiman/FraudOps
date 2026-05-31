"""Metrics for severe class imbalance.

PR-AUC (average precision) is the headline metric. ROC-AUC is reported too but
will look misleadingly high on this dataset — we lead with PR-AUC in the report.

`recall_at_precision` answers the operational question "how many frauds can we
catch while keeping false alarms manageable?" — far more useful than F1 alone
when the cost of a false positive (investigation time) differs from the cost
of a false negative (chargeback loss).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)


@dataclass(frozen=True)
class ClassificationReport:
    pr_auc: float
    roc_auc: float
    f1_at_threshold: float
    threshold: float
    recall_at_precision_target: float
    precision_target: float

    def to_dict(self) -> dict[str, float]:
        return {
            "pr_auc": self.pr_auc,
            "roc_auc": self.roc_auc,
            "f1_at_threshold": self.f1_at_threshold,
            "threshold": self.threshold,
            "recall_at_precision_target": self.recall_at_precision_target,
            "precision_target": self.precision_target,
        }


def recall_at_precision(y_true: np.ndarray, y_score: np.ndarray, target: float = 0.9) -> float:
    """Highest recall achievable while keeping precision >= target. 0.0 if unattainable."""
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    mask = precision >= target
    return float(recall[mask].max()) if mask.any() else 0.0


def evaluate(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    precision_target: float = 0.9,
) -> ClassificationReport:
    y_pred = (y_score >= threshold).astype(int)
    return ClassificationReport(
        pr_auc=float(average_precision_score(y_true, y_score)),
        roc_auc=float(roc_auc_score(y_true, y_score)),
        f1_at_threshold=float(f1_score(y_true, y_pred)),
        threshold=float(threshold),
        recall_at_precision_target=recall_at_precision(y_true, y_score, precision_target),
        precision_target=float(precision_target),
    )
