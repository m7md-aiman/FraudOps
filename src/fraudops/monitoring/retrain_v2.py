"""Day 9 drift-response retraining helper.

Trains v2 with the same algorithm + config as the champion v1, but on
stream-half data (the more-recent 40% of the dataset). Same hyperparameters
isolates "trained on new data" from "changed the model" so the v1 vs v2
comparison is honest.

The 80/20 split inside stream is chronological (mergesort by Time) for the
same reason every other split in this project is — random splits leak future
into evaluation.
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression

CHAMPION_CONFIG = dict(
    penalty="l2",
    C=1.0,
    class_weight="balanced",
    max_iter=2000,
    solver="lbfgs",
    n_jobs=-1,
    random_state=42,
)


def champion_estimator() -> LogisticRegression:
    """Fresh LogReg matching the v1 champion config exactly."""
    return LogisticRegression(**CHAMPION_CONFIG)


def stream_time_split(stream: pd.DataFrame, train_fraction: float = 0.8):
    """Chronological train/holdout split inside stream.parquet."""
    ordered = stream.sort_values("Time", kind="mergesort").reset_index(drop=True)
    cutoff = int(len(ordered) * train_fraction)
    return ordered.iloc[:cutoff].copy(), ordered.iloc[cutoff:].copy()
