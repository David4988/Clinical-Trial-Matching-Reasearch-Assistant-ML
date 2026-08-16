"""Structured feature-importance / SHAP evidence.

The ML pipeline (NOT an LLM) produces the feature evidence. SHAP is used for
tree models when available; otherwise we fall back to the model's native
importances (tree ``feature_importances_`` or absolute logistic-regression
coefficients). The import of ``shap`` is guarded so a missing/broken install
never crashes the pipeline.
"""
from __future__ import annotations

import numpy as np

try:  # optional dependency
    import shap  # type: ignore

    _SHAP_AVAILABLE = True
except Exception:  # pragma: no cover - depends on environment
    _SHAP_AVAILABLE = False


def shap_available() -> bool:
    return _SHAP_AVAILABLE


def _select_positive(sv) -> np.ndarray:
    """Normalise SHAP output to a 2D ``(n_samples, n_features)`` array for the
    positive class. Handles both the legacy list form ``[neg, pos]`` and the
    newer 3D array form ``(n_samples, n_features, n_classes)``.
    """
    if isinstance(sv, list):
        sv = sv[-1]
    sv = np.asarray(sv)
    if sv.ndim == 3:  # (n_samples, n_features, n_classes)
        sv = sv[..., -1]
    return sv


def _native_importance(model, feature_names: list[str]) -> list[dict]:
    """Importance from the model itself (no SHAP)."""
    estimator = model
    # unwrap sklearn Pipeline (e.g. scaler + logistic regression)
    if hasattr(model, "named_steps"):
        estimator = model.named_steps.get("clf", model)

    if hasattr(estimator, "feature_importances_"):
        vals = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        vals = np.abs(np.asarray(estimator.coef_, dtype=float)).ravel()
    else:
        return []

    order = np.argsort(vals)[::-1]
    return [
        {"feature": feature_names[i], "impact": round(float(vals[i]), 6)}
        for i in order
    ]


def global_importance(
    model,
    model_name: str,
    X_background,
    feature_names: list[str],
    top_k: int = 20,
    is_tree: bool = False,
) -> tuple[list[dict], str]:
    """Return ``(importances, method)`` where importances is a ranked list of
    ``{"feature", "impact"}`` dicts.
    """
    if _SHAP_AVAILABLE and is_tree:
        try:
            estimator = model
            explainer = shap.TreeExplainer(estimator)
            sv = _select_positive(explainer.shap_values(X_background))
            mean_abs = np.abs(sv).mean(axis=0).ravel()
            order = np.argsort(mean_abs)[::-1]
            ranked = [
                {"feature": feature_names[i], "impact": round(float(mean_abs[i]), 6)}
                for i in order
            ]
            return ranked[:top_k], "shap_tree"
        except Exception:
            # fall through to native importance on any SHAP failure
            pass

    return _native_importance(model, feature_names)[:top_k], "native"


def local_contributors(
    model,
    model_name: str,
    x_row,
    feature_names: list[str],
    top_k: int = 8,
    is_tree: bool = False,
) -> tuple[list[dict], str]:
    """Per-prediction contributors for a single feature row.

    Uses SHAP for tree models when available; otherwise returns the global native
    importances (clearly labelled as such via the returned ``method``).
    """
    x_row = np.asarray(x_row, dtype=float).reshape(1, -1)
    if _SHAP_AVAILABLE and is_tree:
        try:
            explainer = shap.TreeExplainer(model)
            sv = _select_positive(explainer.shap_values(x_row))
            contrib = np.asarray(sv)[0].ravel()
            order = np.argsort(np.abs(contrib))[::-1]
            ranked = [
                {"feature": feature_names[i], "impact": round(float(contrib[i]), 6)}
                for i in order
            ]
            return ranked[:top_k], "shap_local"
        except Exception:
            pass

    ranked, _ = global_importance(
        model, model_name, x_row, feature_names, top_k=top_k, is_tree=is_tree
    )
    return ranked, "native_global"
