"""One-time chronological split into train.parquet + stream.parquet.

Run once after the CSV is in place. Every training / streaming script downstream
loads these parquet files instead of re-sorting the 285k-row CSV.

  train.parquet   first TRAIN_FRACTION of rows ordered by Time  -> model fits
  stream.parquet  remaining rows                                -> Day 8 drift simulation
"""

from __future__ import annotations

import sys

from fraudops.config import CONFIG
from fraudops.data.load import load_raw
from fraudops.data.split import chronological_split, write_split


def main() -> int:
    df = load_raw()
    train, stream = chronological_split(df, CONFIG.train_fraction)
    train_path, stream_path = write_split(train, stream)

    print(f"train : {len(train):>7,} rows, {int(train['Class'].sum())} positives "
          f"({train['Class'].mean():.4%}) -> {train_path}")
    print(f"stream: {len(stream):>7,} rows, {int(stream['Class'].sum())} positives "
          f"({stream['Class'].mean():.4%}) -> {stream_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
