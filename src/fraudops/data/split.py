"""Chronological train/stream split based on the Time column.

We split chronologically, not randomly, for two reasons:

1. Fraud patterns evolve over time. A random split leaks future transactions
   into training and overstates how the model will perform on tomorrow's data.
2. We need a "streaming" half to feed the drift simulator. The dataset only
   spans 2 days, so the drift signal is small, but it's *real* drift rather
   than synthetic perturbation.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fraudops.config import CONFIG


def chronological_split(
    df: pd.DataFrame, train_fraction: float = CONFIG.train_fraction
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows in order of `Time`, first `train_fraction` to train, rest to stream."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError(f"train_fraction must be in (0, 1); got {train_fraction}")

    ordered = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    cutoff = int(len(ordered) * train_fraction)
    return ordered.iloc[:cutoff].copy(), ordered.iloc[cutoff:].copy()


def write_split(
    train: pd.DataFrame,
    stream: pd.DataFrame,
    out_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Persist the split as Parquet for fast reloading."""
    target_dir = Path(out_dir) if out_dir is not None else CONFIG.data_processed_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    train_path = target_dir / "train.parquet"
    stream_path = target_dir / "stream.parquet"
    train.to_parquet(train_path, index=False)
    stream.to_parquet(stream_path, index=False)
    return train_path, stream_path
