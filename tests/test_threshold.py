"""Threshold-selection sanity tests."""

from __future__ import annotations

import numpy as np

from fraudops.training.threshold import (
    best_threshold_for_f1,
    best_threshold_for_recall_at_precision,
)


def test_recall_at_precision_picks_highest_recall_in_feasible_region():
    # Scores: 0.9 are positives, 0.8 are mixed, low scores are negatives.
    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    y_score = np.array([0.9, 0.9, 0.9, 0.8, 0.8, 0.1, 0.1, 0.1])

    choice = best_threshold_for_recall_at_precision(y_true, y_score, precision_target=0.9)
    # At threshold 0.9 we predict 3 positives, all correct: precision=1, recall=1.
    assert choice.recall == 1.0
    assert choice.precision >= 0.9


def test_recall_at_precision_falls_back_when_target_unreachable():
    # No threshold can yield precision >= 0.99 here.
    y_true = np.array([1, 0, 0, 1, 0])
    y_score = np.array([0.6, 0.6, 0.5, 0.5, 0.4])
    choice = best_threshold_for_recall_at_precision(y_true, y_score, precision_target=0.99)
    # Should still return something (the highest-precision threshold).
    assert 0.0 <= choice.precision <= 1.0


def test_best_f1_threshold_at_least_as_good_as_default():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=500)
    # Mildly informative score
    y_score = y_true * 0.6 + rng.uniform(0, 0.4, size=500)
    f1_choice = best_threshold_for_f1(y_true, y_score)
    # F1 at the tuned threshold must be >= F1 at threshold=0.5
    y_pred_default = (y_score >= 0.5).astype(int)
    tp = int(((y_pred_default == 1) & (y_true == 1)).sum())
    fp = int(((y_pred_default == 1) & (y_true == 0)).sum())
    fn = int(((y_pred_default == 0) & (y_true == 1)).sum())
    p = tp / (tp + fp) if (tp + fp) else 0
    r = tp / (tp + fn) if (tp + fn) else 0
    f1_default = 0 if (p + r) == 0 else 2 * p * r / (p + r)
    assert f1_choice.f1 + 1e-9 >= f1_default
