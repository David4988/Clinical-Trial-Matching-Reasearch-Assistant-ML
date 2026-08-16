"""End-to-end smoke test on a tiny synthetic sample: pipeline -> model -> IO ->
metrics -> explanation output shape. Runs in a few seconds, no network."""
import joblib
import numpy as np

from scripts.make_synthetic_sample import generate_synthetic
from src.evaluation.metrics import compute_metrics
from src.explainability.shap_explainer import local_contributors
from src.models import build_model, is_tree_model
from src.pipeline import build_datasets
from src.utils.logging_utils import load_yaml

REQUIRED_METRIC_KEYS = {
    "recall", "precision", "f1", "specificity", "false_negative_rate",
    "auroc", "auprc", "confusion_matrix",
}


def _config():
    from pathlib import Path
    cfg = load_yaml(Path(__file__).resolve().parents[1] / "configs" / "baseline.yaml")
    return cfg


def test_pipeline_train_io_predict(tmp_path):
    data_dir = tmp_path / "synthetic"
    generate_synthetic(data_dir, n_patients=16, seed=42)

    config = _config()
    data = build_datasets(config, data_dir, mode="quick")

    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]
    feat_cols = data["feature_columns"]

    # patient-level split must not overlap
    assert set(data["groups_train"]).isdisjoint(set(data["groups_test"]))
    assert len(feat_cols) > 10
    assert not X_train.isna().any().any()

    # train a fast model
    model = build_model("logistic_regression", {"max_iter": 200, "class_weight": "balanced"})
    model.fit(X_train, y_train)

    # save + reload (joblib round-trip of a locally-produced artifact)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    reloaded = joblib.load(path)

    y_prob = reloaded.predict_proba(X_test[feat_cols])[:, 1]
    assert y_prob.shape[0] == len(X_test)
    assert np.all((y_prob >= 0) & (y_prob <= 1))

    metrics = compute_metrics(y_test, y_prob, threshold=0.5)
    assert REQUIRED_METRIC_KEYS.issubset(metrics.keys())

    # explanation output structure
    contributors, method = local_contributors(
        reloaded, "logistic_regression", X_test[feat_cols].iloc[0].to_numpy(),
        feat_cols, top_k=5, is_tree=is_tree_model("logistic_regression"),
    )
    assert isinstance(contributors, list) and len(contributors) <= 5
    for c in contributors:
        assert set(c.keys()) == {"feature", "impact"}
    assert isinstance(method, str)
