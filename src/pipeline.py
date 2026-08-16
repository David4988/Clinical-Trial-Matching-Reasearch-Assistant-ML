"""Shared data->features pipeline used by train.py and scripts/prepare_data.py.

Keeping the load -> split -> preprocess -> feature steps in one place guarantees
that training, evaluation and preparation all build the design matrix the same
way (same columns, same train-fitted imputation).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.loader import load_psv_dataset
from src.data.splitter import split_frame
from src.features.temporal_features import build_features
from src.preprocessing.preprocessor import Preprocessor


def resolve_max_patients(config: dict, mode: str) -> int | None:
    return config.get("modes", {}).get(mode, {}).get("max_patients")


def build_datasets(config: dict, data_dir: str | Path, mode: str = "quick") -> dict:
    """Load data and return train/test design matrices plus metadata.

    Returns a dict with X_train, y_train, groups_train, X_test, y_test,
    groups_test, feature_columns, preprocessor and meta.
    """
    max_patients = resolve_max_patients(config, mode)
    df = load_psv_dataset(data_dir, max_patients=max_patients)

    split_cfg = config["split"]
    train_df, test_df = split_frame(
        df,
        test_size=split_cfg["test_size"],
        random_seed=split_cfg["random_seed"],
        label_col=config["dataset"].get("label_column"),
    )

    # Columns whose train-median we need for imputation (features + demographics).
    feat_cfg = config["features"]
    impute_cols = list(dict.fromkeys(
        feat_cfg["base_columns"] + feat_cfg.get("include_demographics", [])
    ))
    preprocessor = Preprocessor(impute_cols).fit(train_df)

    X_train, y_train, groups_train, feat_cols = build_features(
        train_df, config, preprocessor
    )
    X_test, y_test, groups_test, _ = build_features(test_df, config, preprocessor)

    # Guarantee identical columns/order between train and test.
    X_test = X_test.reindex(columns=feat_cols, fill_value=0.0)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "groups_train": groups_train,
        "X_test": X_test,
        "y_test": y_test,
        "groups_test": groups_test,
        "feature_columns": feat_cols,
        "preprocessor": preprocessor,
        "meta": {
            "data_dir": str(data_dir),
            "mode": mode,
            "max_patients": max_patients,
            "n_patients_total": int(df["patient_id"].nunique()),
            "n_patients_train": int(train_df["patient_id"].nunique()),
            "n_patients_test": int(test_df["patient_id"].nunique()),
            "n_rows_train": int(len(X_train)),
            "n_rows_test": int(len(X_test)),
            "n_features": len(feat_cols),
            "train_positive_rows": int(y_train.sum()),
            "test_positive_rows": int(y_test.sum()),
        },
    }
