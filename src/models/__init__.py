"""Model registry.

Add a new model by creating a module with ``NAME``, ``NEEDS_SCALING`` and a
``build(params)`` function, then registering it here. Enable/disable models via
``model.candidates`` in the config — no code change needed to toggle them.
"""
from __future__ import annotations

from src.models import logistic_regression, random_forest, xgboost_model

_MODULES = {
    logistic_regression.NAME: logistic_regression,
    random_forest.NAME: random_forest,
    xgboost_model.NAME: xgboost_model,
}

TREE_MODELS = {random_forest.NAME, xgboost_model.NAME}


def available_models() -> list[str]:
    return list(_MODULES.keys())


def build_model(name: str, params: dict):
    if name not in _MODULES:
        raise KeyError(
            f"Unknown model '{name}'. Available: {available_models()}"
        )
    return _MODULES[name].build(params)


def is_tree_model(name: str) -> bool:
    return name in TREE_MODELS
