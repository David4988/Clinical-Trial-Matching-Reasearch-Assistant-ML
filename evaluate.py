#!/usr/bin/env python3
"""Evaluate the saved best model on the cached test set.

    python evaluate.py                     # uses latest trained model + cached test set
    python evaluate.py --model deterioration_xgboost

Reads data/processed/dataset.joblib (written by train.py) and a saved model under
models/. Prints full metrics + a threshold sweep + calibration bins and writes
reports/evaluation_<ts>.json. Run train.py first.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import (  # noqa: E402
    calibration_bins,
    compute_metrics,
    threshold_analysis,
)
from src.utils.logging_utils import get_logger, load_yaml, save_json, timestamp  # noqa: E402


def _resolve_model_dir(name: str | None) -> Path:
    models_root = REPO_ROOT / "models"
    if name:
        path = models_root / name
    else:
        pointer = models_root / "latest_model.txt"
        if not pointer.exists():
            raise FileNotFoundError(
                "No trained model found. Run:  python train.py --mode quick"
            )
        path = models_root / pointer.read_text().strip()
    if not (path / "model.joblib").exists():
        raise FileNotFoundError(f"model.joblib not found in {path}. Train first.")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=None, help="model dir name under models/")
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "baseline.yaml"))
    ap.add_argument("--processed", default=str(REPO_ROOT / "data" / "processed" / "dataset.joblib"))
    args = ap.parse_args()

    logger = get_logger("evaluate")
    config = load_yaml(args.config)

    proc_path = Path(args.processed)
    if not proc_path.exists():
        raise FileNotFoundError(
            f"{proc_path} missing. Run:  python train.py --mode quick"
        )
    # joblib.load is used only on artifacts this repo produced locally (train.py);
    # do not point --processed / --model at files from untrusted sources.
    data = joblib.load(proc_path)
    X_test, y_test, feat_cols = data["X_test"], data["y_test"], data["feature_columns"]

    model_dir = _resolve_model_dir(args.model)
    model = joblib.load(model_dir / "model.joblib")
    logger.info(f"Evaluating {model_dir.name} on {len(X_test)} test rows "
                f"({int(y_test.sum())} positives)")

    y_prob = model.predict_proba(X_test[feat_cols])[:, 1]
    threshold = config["evaluation"]["decision_threshold"]
    metrics = compute_metrics(y_test, y_prob, threshold=threshold)
    sweep = threshold_analysis(y_test, y_prob, config["evaluation"]["threshold_sweep"])
    calib = calibration_bins(y_test, y_prob)

    # ---- console report -----------------------------------------------------
    logger.info("\n=== Headline metrics (threshold=%.2f) ===" % threshold)
    for k in ("recall", "precision", "f1", "auroc", "auprc", "specificity",
              "false_negative_rate", "brier_score"):
        logger.info(f"  {k:<20} {metrics.get(k)}")
    logger.info(f"  confusion_matrix     {metrics['confusion_matrix']}")

    logger.info("\n=== Threshold sweep ===")
    logger.info(f"{'thr':>5}{'recall':>9}{'prec':>9}{'f1':>9}{'spec':>9}{'FNR':>9}")
    for r in sweep:
        logger.info(
            f"{r['threshold']:>5}{r['recall']:>9}{r['precision']:>9}"
            f"{r['f1']:>9}{r['specificity']:>9}{r['false_negative_rate']:>9}"
        )

    logger.info(
        "\nEarly-warning note: for deterioration prediction, recall and lead time "
        "matter most — a missed event (false negative) is far costlier than a false "
        "alarm. Choose an operating threshold from the sweep accordingly."
    )

    ts = timestamp()
    out = REPO_ROOT / "reports" / f"evaluation_{ts}.json"
    save_json(
        {
            "model": model_dir.name,
            "headline_metrics": metrics,
            "threshold_sweep": sweep,
            "calibration_bins": calib,
        },
        out,
    )
    logger.info(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
