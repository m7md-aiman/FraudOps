# Dataset

Kaggle — **Credit Card Fraud Detection** by Machine Learning Group, ULB.
<https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>

- 284,807 transactions, 492 fraudulent (~0.172%)
- 31 columns: `Time`, `Amount`, `V1`..`V28` (PCA-anonymized), `Class` (target)
- 2 days of European cardholder transactions, September 2013
- ~150 MB CSV (~70 MB compressed)

The CSV is **not** committed to git.

## How to get it

### Option A — Browser (recommended)

1. Open <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>.
2. Sign in (free Kaggle account), accept the dataset terms.
3. Click **Download** (top-right). You get `archive.zip` (~70 MB).
4. Unzip. You get `creditcard.csv`.
5. Place it at exactly: `data/raw/creditcard.csv`.

### Option B — Kaggle CLI

```bash
pip install kaggle
# Put your API token at ~/.kaggle/kaggle.json (chmod 600)
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw --unzip
```

## Sanity check

After placing the file:

```python
import pandas as pd
df = pd.read_csv("data/raw/creditcard.csv")
assert df.shape == (284807, 31), df.shape
assert df["Class"].sum() == 492
assert set(df.columns) >= {"Time", "Amount", "Class"} | {f"V{i}" for i in range(1, 29)}
```

`src/fraudops/data/load.py` runs this check on every load.

## Why no DVC?

We considered DVC for dataset versioning. The dataset is static (a 2013 snapshot, never updated upstream) and is 150 MB, so the value-add is small and the operational complexity is real. The chronological split is reproducible from a fixed `TRAIN_FRACTION`, which is what we actually need.
