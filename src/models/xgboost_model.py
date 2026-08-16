"""XGBoost gradient-boosting baseline.

``scale_pos_weight`` is set automatically at train time (see train.py) to handle
class imbalance unless the config provides it explicitly.
"""
from __future__ import annotations

from xgboost import XGBClassifier

NAME = "xgboost"
NEEDS_SCALING = False


def build(params: dict) -> XGBClassifier:
    params = dict(params or {})
    params.setdefault("random_state", 42)
    params.setdefault("eval_metric", "logloss")
    params.setdefault("n_jobs", -1)
    return XGBClassifier(**params)
