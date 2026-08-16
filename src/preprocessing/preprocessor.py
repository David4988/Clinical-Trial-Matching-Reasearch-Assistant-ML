"""Preprocessing: imputation statistics fitted on TRAIN only.

We keep this intentionally small. The heavy lifting (per-patient forward-fill,
rolling statistics) happens in :mod:`src.features.temporal_features`, which uses
the median values fitted here to fill any values that remain missing.

Fitting medians on the training split only avoids leaking test information.
"""
from __future__ import annotations

import pandas as pd


class Preprocessor:
    """Learns per-column median values from the training data."""

    def __init__(self, columns: list[str]):
        self.columns = list(columns)
        self.medians_: dict[str, float] = {}
        self.fitted_ = False

    def fit(self, train_df: pd.DataFrame) -> "Preprocessor":
        for col in self.columns:
            if col in train_df.columns:
                median = train_df[col].median()
                # If a column is entirely NaN in train, fall back to 0.0.
                self.medians_[col] = float(median) if pd.notna(median) else 0.0
            else:
                self.medians_[col] = 0.0
        self.fitted_ = True
        return self

    def median(self, col: str) -> float:
        if not self.fitted_:
            raise RuntimeError("Preprocessor.fit() must be called before use")
        return self.medians_.get(col, 0.0)

    def to_dict(self) -> dict:
        return {"columns": self.columns, "medians": self.medians_}
