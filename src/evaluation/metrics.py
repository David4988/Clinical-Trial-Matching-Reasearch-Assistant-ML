"""Evaluation metrics for deterioration prediction.

We do NOT optimise for accuracy. For a rare, high-stakes event, recall
(sensitivity), AUPRC and the false-negative rate matter far more — a missed
deterioration is much worse than a false alarm. We also expose a threshold sweep
because the default 0.5 cut-off is rarely the clinically useful operating point.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    """ROC AUC, or None when only one class is present (undefined)."""
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_prob))


def compute_metrics(
    y_true, y_prob, threshold: float = 0.5
) -> dict:
    """Return a dict of the metrics that matter for this problem."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)
    recall = tp / (tp + fn) if (tp + fn) else 0.0          # sensitivity
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    fnr = fn / (fn + tp) if (fn + tp) else 0.0             # false-negative rate

    return {
        "threshold": threshold,
        "n": int(len(y_true)),
        "positives": int(tp + fn),
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "specificity": round(specificity, 4),
        "false_negative_rate": round(fnr, 4),
        "auroc": (round(v, 4) if (v := _safe_auc(y_true, y_prob)) is not None else None),
        "auprc": round(float(average_precision_score(y_true, y_prob)), 4)
        if len(np.unique(y_true)) > 1
        else None,
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4)
        if len(np.unique(y_true)) > 1
        else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def threshold_analysis(y_true, y_prob, thresholds: list[float]) -> list[dict]:
    """Metrics at several thresholds — pick an operating point deliberately."""
    rows = []
    for t in thresholds:
        m = compute_metrics(y_true, y_prob, threshold=t)
        rows.append(
            {
                "threshold": t,
                "recall": m["recall"],
                "precision": m["precision"],
                "f1": m["f1"],
                "specificity": m["specificity"],
                "false_negative_rate": m["false_negative_rate"],
            }
        )
    return rows


def calibration_bins(y_true, y_prob, n_bins: int = 10) -> list[dict]:
    """Reliability data: mean predicted vs observed frequency per probability bin."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if mask.sum() == 0:
            continue
        out.append(
            {
                "bin": f"[{lo:.1f},{hi:.1f})",
                "count": int(mask.sum()),
                "mean_predicted": round(float(y_prob[mask].mean()), 4),
                "observed_frequency": round(float(y_true[mask].mean()), 4),
            }
        )
    return out


def comparison_table(results: dict[str, dict]) -> str:
    """Render a plain-text comparison table for several models.

    ``results`` maps model_name -> metrics dict (from :func:`compute_metrics`).
    """
    header = f"{'Model':<20}{'AUROC':>8}{'AUPRC':>8}{'Recall':>8}{'Precision':>11}{'F1':>7}{'FNR':>7}"
    line = "-" * len(header)
    rows = [header, line]

    def fmt(v):
        return f"{v:.3f}" if isinstance(v, (int, float)) else "n/a"

    for name, m in results.items():
        rows.append(
            f"{name:<20}"
            f"{fmt(m.get('auroc')):>8}"
            f"{fmt(m.get('auprc')):>8}"
            f"{fmt(m.get('recall')):>8}"
            f"{fmt(m.get('precision')):>11}"
            f"{fmt(m.get('f1')):>7}"
            f"{fmt(m.get('false_negative_rate')):>7}"
        )
    return "\n".join(rows)
