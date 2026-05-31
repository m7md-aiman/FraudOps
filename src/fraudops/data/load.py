"""Load the Kaggle Credit Card Fraud CSV with a sanity check.

The dataset is a fixed 2013 snapshot (mlg-ulb on Kaggle). The check below catches
the most common user error — pointing at the wrong CSV or a truncated download —
before we waste time training on bad data.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fraudops.config import CONFIG

EXPECTED_ROWS = 284_807
EXPECTED_POSITIVES = 492
FEATURE_COLUMNS = ["Time", "Amount", *[f"V{i}" for i in range(1, 29)]]
TARGET_COLUMN = "Class"


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Read the raw CSV and verify it matches the published dataset."""
    csv_path = Path(path) if path is not None else CONFIG.data_raw_path
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. See data/README.md for download instructions."
        )

    df = pd.read_csv(csv_path)

    # Shape + label-count check catches truncated downloads.
    if df.shape != (EXPECTED_ROWS, len(FEATURE_COLUMNS) + 1):
        raise ValueError(f"Unexpected shape {df.shape}; expected ({EXPECTED_ROWS}, 31).")
    if int(df[TARGET_COLUMN].sum()) != EXPECTED_POSITIVES:
        raise ValueError(
            f"Unexpected positive count {int(df[TARGET_COLUMN].sum())}; "
            f"expected {EXPECTED_POSITIVES}."
        )
    missing = set(FEATURE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")

    return df
