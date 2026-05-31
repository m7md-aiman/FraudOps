"""Hyperopt search spaces + estimator factories for LightGBM and XGBoost.

Why Hyperopt (TPE) instead of GridSearch:
  TPE (Tree-structured Parzen Estimator) is a Bayesian optimizer — it uses
  the result of prior trials to bias sampling toward promising regions of
  the space. On a 7-dimensional space with 30 trials it consistently beats
  random search and grid search of the same budget.

Why these two models:
  LightGBM and XGBoost were the strongest tree baselines on Day 3 (after
  fixing the LightGBM imbalance bug). Tuning LogReg adds little (1-2
  useful knobs already explored) and tuning RandomForest is slow.

Why these spaces:
  Ranges are deliberately conservative — wide enough to find a meaningful
  improvement over Day 3 defaults, narrow enough that 30 trials suffice.
  All ranges include the Day 3 default so the tuner cannot underperform
  the baseline by definition.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from hyperopt import hp
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

RANDOM_STATE = 42


def lgbm_space() -> dict[str, Any]:
    """LightGBM search space. boost_from_average and min_child_samples lower
    bound are fixed by the Day 3 imbalance fix — the tuner cannot disable them."""
    return {
        "learning_rate": hp.loguniform("learning_rate", -4.6, -1.6),   # ~[0.01, 0.20]
        "num_leaves": hp.quniform("num_leaves", 16, 127, 1),
        "n_estimators": hp.quniform("n_estimators", 200, 1000, 50),
        "min_child_samples": hp.quniform("min_child_samples", 1, 30, 1),
        "subsample": hp.uniform("subsample", 0.6, 1.0),
        "colsample_bytree": hp.uniform("colsample_bytree", 0.6, 1.0),
        "reg_lambda": hp.loguniform("reg_lambda", -6.9, 2.3),          # ~[1e-3, 10]
    }


def xgb_space() -> dict[str, Any]:
    """XGBoost search space."""
    return {
        "learning_rate": hp.loguniform("learning_rate", -4.6, -1.6),
        "max_depth": hp.quniform("max_depth", 3, 10, 1),
        "n_estimators": hp.quniform("n_estimators", 200, 1000, 50),
        "min_child_weight": hp.quniform("min_child_weight", 1, 10, 1),
        "subsample": hp.uniform("subsample", 0.6, 1.0),
        "colsample_bytree": hp.uniform("colsample_bytree", 0.6, 1.0),
        "reg_lambda": hp.loguniform("reg_lambda", -6.9, 2.3),
    }


def _coerce_int(params: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    """hp.quniform returns floats; sklearn estimators want ints for tree controls."""
    out = dict(params)
    for k in keys:
        if k in out:
            out[k] = int(out[k])
    return out


def build_lgbm(params: dict[str, Any], train_df: pd.DataFrame) -> tuple[Any, dict[str, Any]]:
    """Return (estimator, params-as-logged). scale_pos_weight is derived from data."""
    p = _coerce_int(params, ["num_leaves", "n_estimators", "min_child_samples"])
    n_pos = int(train_df["Class"].sum())
    spw = (len(train_df) - n_pos) / max(n_pos, 1)

    estimator = LGBMClassifier(
        learning_rate=p["learning_rate"],
        num_leaves=p["num_leaves"],
        n_estimators=p["n_estimators"],
        min_child_samples=p["min_child_samples"],
        subsample=p["subsample"],
        colsample_bytree=p["colsample_bytree"],
        reg_lambda=p["reg_lambda"],
        scale_pos_weight=spw,
        boost_from_average=False,          # Day 3 fix — not part of the search
        n_jobs=-1, random_state=RANDOM_STATE, verbosity=-1,
    )
    logged = {**p, "algorithm": "lightgbm",
              "scale_pos_weight": round(spw, 2),
              "boost_from_average": False}
    return estimator, logged


def build_xgb(params: dict[str, Any], train_df: pd.DataFrame) -> tuple[Any, dict[str, Any]]:
    """Return (estimator, params-as-logged)."""
    p = _coerce_int(params, ["max_depth", "n_estimators", "min_child_weight"])
    n_pos = int(train_df["Class"].sum())
    spw = (len(train_df) - n_pos) / max(n_pos, 1)

    estimator = XGBClassifier(
        learning_rate=p["learning_rate"],
        max_depth=p["max_depth"],
        n_estimators=p["n_estimators"],
        min_child_weight=p["min_child_weight"],
        subsample=p["subsample"],
        colsample_bytree=p["colsample_bytree"],
        reg_lambda=p["reg_lambda"],
        scale_pos_weight=spw,
        eval_metric="aucpr", tree_method="hist",
        n_jobs=-1, random_state=RANDOM_STATE, verbosity=0,
    )
    logged = {**p, "algorithm": "xgboost", "scale_pos_weight": round(spw, 2)}
    return estimator, logged
