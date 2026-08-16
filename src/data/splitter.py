"""Patient-level train/test splitting.

CRITICAL: split by PATIENT, never by row. If observations from one patient land
in both train and test, the model can memorise that patient and leak future
information, giving falsely optimistic metrics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _split_group(patients: np.ndarray, test_size: float, rng) -> tuple[list, list]:
    patients = patients.copy()
    rng.shuffle(patients)
    if len(patients) == 0:
        return [], []
    n_test = max(1, int(round(len(patients) * test_size)))
    n_test = min(n_test, len(patients) - 1) if len(patients) > 1 else 0
    return patients[n_test:].tolist(), patients[:n_test].tolist()


def patient_level_split(
    df: pd.DataFrame,
    test_size: float = 0.25,
    random_seed: int = 42,
    id_col: str = "patient_id",
    label_col: str | None = None,
) -> tuple[list[str], list[str]]:
    """Return ``(train_ids, test_ids)`` — disjoint lists of patient ids.

    When ``label_col`` is provided and present, the split is STRATIFIED at the
    patient level: patients who are ever positive and patients who are never
    positive are split separately, so both classes appear in train and test even
    when positives are rare. A patient still never appears in both splits.
    """
    if id_col not in df.columns:
        raise KeyError(f"'{id_col}' column required for patient-level split")

    rng = np.random.default_rng(random_seed)

    if label_col and label_col in df.columns:
        ever_pos = df.groupby(id_col)[label_col].max()
        pos = np.array(sorted(ever_pos[ever_pos == 1].index))
        neg = np.array(sorted(ever_pos[ever_pos != 1].index))
        train_pos, test_pos = _split_group(pos, test_size, rng)
        train_neg, test_neg = _split_group(neg, test_size, rng)
        train_ids = sorted(train_pos + train_neg)
        test_ids = sorted(test_pos + test_neg)
        return train_ids, test_ids

    patients = np.array(sorted(df[id_col].unique()))
    train_ids, test_ids = _split_group(patients, test_size, rng)
    return sorted(train_ids), sorted(test_ids)


def split_frame(
    df: pd.DataFrame,
    test_size: float = 0.25,
    random_seed: int = 42,
    id_col: str = "patient_id",
    label_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``df`` into ``(train_df, test_df)`` with no patient overlap."""
    train_ids, test_ids = patient_level_split(
        df, test_size, random_seed, id_col, label_col
    )
    train_df = df[df[id_col].isin(train_ids)].reset_index(drop=True)
    test_df = df[df[id_col].isin(test_ids)].reset_index(drop=True)
    return train_df, test_df
