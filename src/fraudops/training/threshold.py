"""Decision-threshold selection.

Two helpers, two different questions:

  best_threshold_for_recall_at_precision(...)
      "Catch as many frauds as possible while keeping precision >= P."
      This matches what an operational fraud team actually wants — they have a
      precision budget (false alarms cost investigator time), and they want
      to maximize coverage inside that budget. THIS is the headline operating
      point we ship for serving.

  best_threshold_for_f1(...)
      "Balance precision and recall equally."
      Useful as a tie-breaker / reference number for the report. Not what we
      operate on, because the symmetric F1 assumption (FP cost == FN cost)
      is wrong for fraud (FN cost — chargeback — is much higher than FP).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import precision_recall_curve


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    precision: float
    recall: float
    f1: float


def _f1(precision: float, recall: float) -> float:
    return 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)


def best_threshold_for_recall_at_precision(
    y_true: np.ndarray, y_score: np.ndarray, precision_target: float = 0.9
) -> ThresholdChoice:
    """Highest recall achievable while precision >= precision_target. If no
    threshold satisfies the target, return the threshold with the highest
    precision (recall will be 0 and the report will flag it)."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    # precision/recall arrays have len(thresholds)+1 (sklearn convention);
    # the last point (precision=1.0, recall=0.0) has no associated threshold.
    p, r, t = precision[:-1], recall[:-1], thresholds

    mask = p >= precision_target
    if not mask.any():
        idx = int(np.argmax(p))
    else:
        # among feasible points, take the highest recall
        feasible_recall = np.where(mask, r, -np.inf)
        idx = int(np.argmax(feasible_recall))
    return ThresholdChoice(
        threshold=float(t[idx]),
        precision=float(p[idx]),
        recall=float(r[idx]),
        f1=_f1(float(p[idx]), float(r[idx])),
    )


def best_threshold_for_f1(y_true: np.ndarray, y_score: np.ndarray) -> ThresholdChoice:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    p, r, t = precision[:-1], recall[:-1], thresholds
    f1 = np.where((p + r) > 0, 2 * p * r / (p + r + 1e-12), 0.0)
    idx = int(np.argmax(f1))
    return ThresholdChoice(
        threshold=float(t[idx]),
        precision=float(p[idx]),
        recall=float(r[idx]),
        f1=float(f1[idx]),
    )
