"""Logistic Regression baseline (with feature scaling)."""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NAME = "logistic_regression"
NEEDS_SCALING = True  # informational; scaling is baked into the pipeline below


def build(params: dict) -> Pipeline:
    """Return a scaler + logistic-regression pipeline."""
    params = dict(params or {})
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(**params)),
        ]
    )
