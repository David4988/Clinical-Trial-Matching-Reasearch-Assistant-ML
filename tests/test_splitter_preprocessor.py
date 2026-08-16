"""Patient-level split (no leakage) and preprocessor imputation tests."""
import numpy as np
import pandas as pd

from src.data.splitter import patient_level_split, split_frame
from src.preprocessing.preprocessor import Preprocessor


def _multi_patient(n_patients=20, rows=5):
    frames = []
    for i in range(n_patients):
        frames.append(
            pd.DataFrame(
                {
                    "patient_id": [f"p{i:03d}"] * rows,
                    "HR": np.arange(rows) + i,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_no_patient_overlap():
    df = _multi_patient()
    train_ids, test_ids = patient_level_split(df, test_size=0.25, random_seed=42)
    assert set(train_ids).isdisjoint(test_ids)
    assert len(train_ids) + len(test_ids) == df["patient_id"].nunique()


def test_split_is_deterministic():
    df = _multi_patient()
    a = patient_level_split(df, 0.25, 7)
    b = patient_level_split(df, 0.25, 7)
    assert a == b


def test_split_frame_rows_disjoint():
    df = _multi_patient()
    train_df, test_df = split_frame(df, 0.3, 1)
    assert set(train_df["patient_id"]).isdisjoint(test_df["patient_id"])


def test_stratified_split_keeps_positives_in_both():
    # 20 patients, only 4 ever-positive; stratified split must not dump all
    # positives into one side.
    frames = []
    for i in range(20):
        ever_pos = 1 if i < 4 else 0
        frames.append(
            pd.DataFrame(
                {
                    "patient_id": [f"p{i:03d}"] * 4,
                    "SepsisLabel": [0, 0, ever_pos, ever_pos],
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    train_ids, test_ids = patient_level_split(
        df, test_size=0.25, random_seed=3, label_col="SepsisLabel"
    )
    assert set(train_ids).isdisjoint(test_ids)

    def positives(ids):
        sub = df[df["patient_id"].isin(ids)]
        return sub.groupby("patient_id")["SepsisLabel"].max().sum()

    assert positives(train_ids) >= 1
    assert positives(test_ids) >= 1


def test_preprocessor_median_and_fallback():
    df = pd.DataFrame({"HR": [10.0, 20.0, 30.0, np.nan], "Empty": [np.nan] * 4})
    pre = Preprocessor(["HR", "Empty", "Missing"]).fit(df)
    assert pre.median("HR") == 20.0
    assert pre.median("Empty") == 0.0     # all-NaN column -> 0.0 fallback
    assert pre.median("Missing") == 0.0   # absent column -> 0.0 fallback
