"""Temporal (per-patient) feature engineering.

Turns the long, hourly, one-row-per-timestep table into a design matrix with one
feature row per (patient, timestep). All rolling windows use ONLY the current and
past rows (``min_periods=1``) so there is no future leakage into a timestep's
features.

Feature naming (per base column ``X`` and window ``w`` hours):
    X_current        current (forward-filled) value
    X_mean_{w}h      rolling mean over the last w hours
    X_std_{w}h       rolling std
    X_min_{w}h       rolling min
    X_max_{w}h       rolling max
    X_delta_{w}h     current minus value w hours ago
    X_slope_{w}h     least-squares slope over the last w hours
    X_missing        1 if the raw value at this timestep was missing, else 0

Only columns that actually exist in the data are used — we never fabricate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing.preprocessor import Preprocessor


def _rolling_slope(values: np.ndarray) -> float:
    """Least-squares slope of ``values`` against 0,1,2,... (per-hour trend)."""
    n = len(values)
    if n < 2:
        return 0.0
    x = np.arange(n)
    xm = x.mean()
    denom = ((x - xm) ** 2).sum()
    if denom == 0:
        return 0.0
    ym = values.mean()
    return float(((x - xm) * (values - ym)).sum() / denom)


def _align(grouped_series: pd.Series) -> pd.Series:
    """Realign a groupby().rolling() result back to the original row order."""
    return grouped_series.reset_index(level=0, drop=True).sort_index()


def build_target(df: pd.DataFrame, config: dict) -> pd.Series:
    """Build the training label according to ``config['target']``."""
    ds = config["dataset"]
    target = config.get("target", {})
    label_col = ds["label_column"]
    id_col = "patient_id"

    if label_col not in df.columns:
        raise KeyError(
            f"Label column '{label_col}' not found. Inspect the dataset and set "
            "dataset.label_column correctly before training."
        )

    strategy = target.get("strategy", "current")
    if strategy == "current":
        return df[label_col].fillna(0).astype(int)

    if strategy == "horizon":
        horizon = target.get("prediction_horizon_hours")
        if not horizon:
            raise ValueError(
                "target.strategy=horizon requires target.prediction_horizon_hours "
                "to be set (inspect the dataset first)."
            )
        # Positive if the label is 1 anywhere in [t, t+horizon] for that patient.
        def _future_max(s: pd.Series) -> pd.Series:
            rev = s[::-1]
            fut = rev.rolling(int(horizon) + 1, min_periods=1).max()
            return fut[::-1]

        y = df.groupby(id_col)[label_col].transform(_future_max)
        return y.fillna(0).astype(int)

    raise ValueError(f"Unknown target.strategy: {strategy}")


def build_features(
    df: pd.DataFrame,
    config: dict,
    preprocessor: Preprocessor,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """Return ``(X, y, patient_ids, feature_columns)``.

    ``preprocessor`` supplies median fill values learned on the training split.
    """
    ds = config["dataset"]
    feat_cfg = config["features"]
    id_col = "patient_id"
    time_col = ds.get("time_column")

    df = df.sort_values([id_col] + ([time_col] if time_col else [])).reset_index(drop=True)

    base_columns = [c for c in feat_cfg["base_columns"] if c in df.columns]
    windows = feat_cfg["rolling_windows_hours"]
    ops = set(feat_cfg["operations"])

    # Collect columns in a dict and build the DataFrame once at the end — adding
    # columns one-by-one to a DataFrame is slow and triggers fragmentation warnings.
    cols_data: dict[str, np.ndarray] = {}
    feature_columns: list[str] = []

    def add(name: str, series: pd.Series) -> None:
        cols_data[name] = series.fillna(0.0).to_numpy()
        feature_columns.append(name)

    for col in base_columns:
        raw = df[col]
        # missingness indicator from the RAW value (before imputation)
        if "missing_indicator" in ops:
            add(f"{col}_missing", raw.isna().astype(float))

        # imputed "current" value: forward-fill within patient, then median fill
        cur = df.groupby(id_col)[col].ffill()
        cur = cur.fillna(preprocessor.median(col))
        df["_cur"] = cur  # temp working column for grouped rolling

        if "current" in ops:
            add(f"{col}_current", cur)

        for w in windows:
            g = df.groupby(id_col)["_cur"]
            if "mean" in ops:
                add(f"{col}_mean_{w}h", _align(g.rolling(w, min_periods=1).mean()))
            if "std" in ops:
                add(f"{col}_std_{w}h", _align(g.rolling(w, min_periods=1).std()))
            if "min" in ops:
                add(f"{col}_min_{w}h", _align(g.rolling(w, min_periods=1).min()))
            if "max" in ops:
                add(f"{col}_max_{w}h", _align(g.rolling(w, min_periods=1).max()))
            if "delta" in ops:
                shifted = df.groupby(id_col)["_cur"].shift(w)
                add(f"{col}_delta_{w}h", cur - shifted)
            if "slope" in ops:
                slope = g.rolling(w, min_periods=1).apply(_rolling_slope, raw=True)
                add(f"{col}_slope_{w}h", _align(slope))

    df.drop(columns=["_cur"], inplace=True, errors="ignore")

    # Static demographic features (used as-is; not temporal). Fill with the
    # TRAIN median supplied by the preprocessor to avoid leaking test statistics.
    for demo in feat_cfg.get("include_demographics", []):
        if demo in df.columns:
            add(demo, df[demo].fillna(preprocessor.median(demo)))

    y = build_target(df, config)
    patient_ids = df[id_col]

    X = pd.DataFrame(cols_data, index=df.index)[feature_columns].astype(float)
    return X, y.reset_index(drop=True), patient_ids.reset_index(drop=True), feature_columns
