"""Feature transformation.

The V1..V28 columns are already PCA-projected and standardized by the dataset
authors, so they don't need further scaling. `Amount` is heavy-tailed and on a
different scale, so we standard-scale it for linear models. Tree models
(LightGBM/XGBoost) are scale-invariant and don't need the transform — but
applying the same pipeline keeps the artifact identical across models, which
simplifies serving (one preprocessor, any model).

`Time` is dropped at training time: it's seconds-since-start of the dataset
snapshot, not a real timestamp the model can generalize over. It's only useful
for the chronological split.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

V_COLUMNS = [f"V{i}" for i in range(1, 29)]
AMOUNT_COLUMN = "Amount"
FEATURE_COLUMNS = [*V_COLUMNS, AMOUNT_COLUMN]


def build_preprocessor() -> ColumnTransformer:
    """Identity on V1..V28, StandardScaler on Amount, drop everything else."""
    return ColumnTransformer(
        transformers=[
            ("v_passthrough", "passthrough", V_COLUMNS),
            ("amount_scale", StandardScaler(), [AMOUNT_COLUMN]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(model) -> Pipeline:
    """Wrap preprocessor + model so we can log a single fitted artifact to MLflow."""
    return Pipeline(steps=[("pre", build_preprocessor()), ("model", model)])
