"""Random Forest baseline."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier

NAME = "random_forest"
NEEDS_SCALING = False


def build(params: dict) -> RandomForestClassifier:
    params = dict(params or {})
    params.setdefault("random_state", 42)
    return RandomForestClassifier(**params)
