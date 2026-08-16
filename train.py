#!/usr/bin/env python3
"""Train and compare classical deterioration-prediction baselines.

    python train.py --mode quick                                   # uses synthetic sample
    python train.py --mode quick --data data/raw/training_setA
    python train.py --mode full  --data data/raw/training_setA
    python train.py --mode quick --models logistic_regression,xgboost

Per training run this writes:
    logs/<run_id>/{config.yaml, metrics.json, feature_importance.json, run.log}
    reports/model_comparison_<ts>.{json,md}
    models/deterioration_<best>/{model.joblib, feature_columns.json, metadata.json, metrics.json}
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import comparison_table, compute_metrics  # noqa: E402
from src.explainability.shap_explainer import global_importance, shap_available  # noqa: E402
from src.models import build_model, is_tree_model  # noqa: E402
from src.pipeline import build_datasets  # noqa: E402
from src.utils.logging_utils import (  # noqa: E402
    get_logger,
    load_yaml,
    make_run_id,
    save_json,
    save_yaml,
    setup_run_dir,
    timestamp,
)

MODEL_VERSION = "baseline-v1"
DEFAULT_DATA = REPO_ROOT / "data" / "samples" / "synthetic_setA"


def _resolve_params(config: dict, name: str, mode: str) -> dict:
    return dict(config["model"]["params"].get(name, {}).get(mode, {}))


def _best_model(results: dict[str, dict], primary: str) -> str:
    """Pick the best model by the primary metric, falling back gracefully."""
    def score(name: str) -> float:
        m = results[name]
        for key in (primary, "auprc", "recall", "f1"):
            v = m.get(key)
            if isinstance(v, (int, float)):
                return v
        return -1.0

    return max(results, key=score)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "baseline.yaml"))
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--models", default=None,
                    help="comma-separated override of model.candidates")
    args = ap.parse_args()

    config = load_yaml(args.config)
    candidates = (
        [m.strip() for m in args.models.split(",")]
        if args.models
        else config["model"]["candidates"]
    )
    primary = config["evaluation"]["primary_metric"]
    threshold = config["evaluation"]["decision_threshold"]

    logger = get_logger("train")
    logger.info(f"mode={args.mode}  data={args.data}  models={candidates}")
    logger.info(f"SHAP available: {shap_available()}")

    # --- Build design matrices (shared, leak-free pipeline) ------------------
    data = build_datasets(config, args.data, mode=args.mode)
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]
    feat_cols = data["feature_columns"]
    m = data["meta"]
    logger.info(
        f"patients total={m['n_patients_total']} train={m['n_patients_train']} "
        f"test={m['n_patients_test']} | rows train={m['n_rows_train']} test={m['n_rows_test']} "
        f"| features={m['n_features']}"
    )
    logger.info(
        f"positives: train={m['train_positive_rows']} test={m['test_positive_rows']}"
    )

    # cache processed data for evaluate.py / predict.py --demo
    proc_path = REPO_ROOT / "data" / "processed" / "dataset.joblib"
    proc_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(data, proc_path)

    # class imbalance ratio for xgboost
    n_pos = max(1, int(y_train.sum()))
    n_neg = max(1, int(len(y_train) - y_train.sum()))
    scale_pos_weight = n_neg / n_pos

    results: dict[str, dict] = {}
    trained: dict[str, object] = {}
    importances: dict[str, list] = {}

    for name in candidates:
        run_id = make_run_id(name)
        run_dir = setup_run_dir(REPO_ROOT / "logs", run_id)
        run_log = get_logger(f"train.{name}", run_dir / "run.log")
        params = _resolve_params(config, name, args.mode)
        if name == "xgboost":
            params.setdefault("scale_pos_weight", round(scale_pos_weight, 4))

        run_log.info(f"[{name}] run_id={run_id} params={params}")
        model = build_model(name, params)
        model.fit(X_train, y_train)

        y_prob = model.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, y_prob, threshold=threshold)
        results[name] = metrics
        trained[name] = model
        run_log.info(f"[{name}] metrics={metrics}")

        imp, method = global_importance(
            model, name, X_train, feat_cols, top_k=25, is_tree=is_tree_model(name)
        )
        importances[name] = imp

        # per-run artifacts
        save_yaml({"model": name, "mode": args.mode, "params": params,
                   "config_file": args.config}, run_dir / "config.yaml")
        save_json(metrics, run_dir / "metrics.json")
        save_json({"method": method, "importances": imp},
                  run_dir / "feature_importance.json")

    # --- Comparison report ---------------------------------------------------
    table = comparison_table(results)
    logger.info("\n" + table)
    ts = timestamp()
    save_json({"mode": args.mode, "meta": m, "results": results},
              REPO_ROOT / "reports" / f"model_comparison_{ts}.json")
    (REPO_ROOT / "reports" / f"model_comparison_{ts}.md").write_text(
        f"# Model comparison ({args.mode} mode)\n\n```\n{table}\n```\n"
    )

    # --- Save the best model artifact ---------------------------------------
    best = _best_model(results, primary)
    logger.info(f"Best model by {primary}: {best}")

    model_dir = REPO_ROOT / "models" / f"deterioration_{best}"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(trained[best], model_dir / "model.joblib")
    save_json(feat_cols, model_dir / "feature_columns.json")
    save_json(results[best], model_dir / "metrics.json")
    save_json(
        {
            "name": f"deterioration-{best}",
            "version": MODEL_VERSION,
            "model_type": best,
            "training_mode": args.mode,
            "created": ts,
            "prediction_target": {
                "strategy": config["target"]["strategy"],
                "prediction_horizon_hours": config["target"]["prediction_horizon_hours"],
                "input_window_hours": config["target"]["input_window_hours"],
                "label_column": config["dataset"]["label_column"],
            },
            "training_dataset": {
                "name": config["dataset"]["name"],
                "path": args.data,
                "n_patients_train": m["n_patients_train"],
            },
            "n_features": len(feat_cols),
            "feature_columns": feat_cols,
            "metrics": results[best],
            "top_contributors": importances[best][:10],
        },
        model_dir / "metadata.json",
    )
    (REPO_ROOT / "models" / "latest_model.txt").write_text(model_dir.name)
    logger.info(f"Saved best model -> {model_dir}")
    logger.info("Next:  python evaluate.py    then    python predict.py --demo")


if __name__ == "__main__":
    main()
