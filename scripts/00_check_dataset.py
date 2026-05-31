"""Run this once after dropping creditcard.csv into data/raw/.

It loads the CSV through fraudops.data.load.load_raw, which raises if the file
is missing, truncated, or has the wrong positive count. A clean exit means
the dataset is good to go for Day 2.
"""

from __future__ import annotations

import sys

from fraudops.data.load import load_raw


def main() -> int:
    df = load_raw()
    print(f"OK  shape={df.shape}  positives={int(df['Class'].sum())}")
    print(f"    Time range: {df['Time'].min():.0f} .. {df['Time'].max():.0f} seconds")
    print(f"    Amount stats: min={df['Amount'].min():.2f} max={df['Amount'].max():.2f} "
          f"mean={df['Amount'].mean():.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
