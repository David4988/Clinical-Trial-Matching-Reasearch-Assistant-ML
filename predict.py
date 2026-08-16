#!/usr/bin/env python3
"""Local inference test for a saved model (NOT the app's RiskProvider).

    python predict.py --demo                         # use one row from the cached test set
    python predict.py --input my_features.json       # a JSON object of {feature: value}

Emits a structured result. Missing features are filled with 0 and unknown extra
features are ignored (with a warning).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from src.explainability.shap_explainer import local_contributors  # noqa: E402
from src.models import is_tree_model  # noqa: E402


def _resolve_model_dir(name: str | None) -> Path:
    models_root = REPO_ROOT / "models"
    if name:
        path = models_root / name
    else:
        pointer = models_root / "latest_model.txt"
        if not pointer.exists():
            raise FileNotFoundError("No trained model. Run: python train.py --mode quick")
        path = models_root / pointer.read_text().strip()
    if not (path / "model.joblib").exists():
        raise FileNotFoundError(f"model.joblib not found in {path}. Train first.")
    return path


def _row_from_features(features: dict, feat_cols: list[str]) -> np.ndarray:
    extras = [k for k in features if k not in feat_cols]
    if extras:
        print(f"[warn] ignoring {len(extras)} unknown features (e.g. {extras[:5]})",
              file=sys.stderr)
    return np.array([[float(features.get(c, 0.0)) for c in feat_cols]], dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=None)
    ap.add_argument("--input", default=None, help="JSON file: {feature: value}")
    ap.add_argument("--demo", action="store_true",
                    help="use one row from data/processed/dataset.joblib")
    args = ap.parse_args()

    model_dir = _resolve_model_dir(args.model)
    # joblib.load only reads artifacts this repo produced locally (train.py).
    model = joblib.load(model_dir / "model.joblib")
    metadata = json.loads((model_dir / "metadata.json").read_text())
    feat_cols = json.loads((model_dir / "feature_columns.json").read_text())

    model_type = metadata.get("model_type", "")

    if args.demo:
        proc = REPO_ROOT / "data" / "processed" / "dataset.joblib"
        if not proc.exists():
            raise FileNotFoundError("Run train.py first to create the demo test set.")
        data = joblib.load(proc)
        Xt = data["X_test"][feat_cols]
        yt = data["y_test"]
        # prefer a positive example if one exists, else the first row
        idx = int(yt.values.argmax()) if yt.sum() > 0 else 0
        row = Xt.iloc[[idx]].to_numpy(dtype=float)
    elif args.input:
        features = json.loads(Path(args.input).read_text())
        row = _row_from_features(features, feat_cols)
    else:
        ap.error("provide --demo or --input <file.json>")

    # predict on a named DataFrame (models were fit with feature names)
    prob = float(model.predict_proba(pd.DataFrame(row, columns=feat_cols))[:, 1][0])
    contributors, method = local_contributors(
        model, model_type, row[0], feat_cols, top_k=8,
        is_tree=is_tree_model(model_type),
    )

    result = {
        "prediction": {
            "deterioration_probability": round(prob, 4),
            "prediction_horizon_hours": metadata["prediction_target"]["prediction_horizon_hours"],
            "target_strategy": metadata["prediction_target"]["strategy"],
        },
        "contributors": contributors,
        "explanation_method": method,
        "model": {
            "name": metadata.get("name"),
            "version": metadata.get("version"),
            "model_type": model_type,
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
