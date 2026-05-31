"""Verify the chronological split preserves time order and has no row leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraudops.data.split import chronological_split


def _toy_df(n: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "Time": rng.permutation(n).astype(float),
            "Amount": rng.uniform(0, 100, size=n),
            "Class": rng.integers(0, 2, size=n),
        }
    )


def test_split_sizes_sum_to_input():
    df = _toy_df(100)
    train, stream = chronological_split(df, train_fraction=0.6)
    assert len(train) == 60
    assert len(stream) == 40


def test_split_is_chronological():
    """All training times must be <= all streaming times."""
    df = _toy_df(100)
    train, stream = chronological_split(df, train_fraction=0.6)
    assert train["Time"].max() <= stream["Time"].min()


def test_split_has_no_row_overlap():
    df = _toy_df(100)
    train, stream = chronological_split(df, train_fraction=0.6)
    combined = pd.concat([train, stream]).sort_values("Time").reset_index(drop=True)
    expected = df.sort_values("Time").reset_index(drop=True)
    pd.testing.assert_frame_equal(combined, expected)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5])
def test_split_rejects_bad_fraction(bad: float):
    with pytest.raises(ValueError):
        chronological_split(_toy_df(10), train_fraction=bad)
