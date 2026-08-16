"""Feature-engineering tests, incl. a no-future-leakage check."""
import numpy as np
import pandas as pd

from src.features.temporal_features import build_features
from src.preprocessing.preprocessor import Preprocessor

CONFIG = {
    "dataset": {"time_column": "ICULOS", "label_column": "SepsisLabel"},
    "target": {"strategy": "current"},
    "features": {
        "base_columns": ["HR"],
        "operations": ["current", "mean", "std", "min", "max", "delta", "slope",
                       "missing_indicator"],
        "rolling_windows_hours": [3],
        "include_demographics": [],
    },
}


def _single_patient(hr_values):
    n = len(hr_values)
    return pd.DataFrame(
        {
            "patient_id": ["p1"] * n,
            "ICULOS": range(1, n + 1),
            "HR": hr_values,
            "SepsisLabel": [0] * n,
        }
    )


def test_no_nan_and_expected_columns():
    df = _single_patient([80, 82, 84, 86, 88])
    pre = Preprocessor(["HR"]).fit(df)
    X, y, groups, cols = build_features(df, CONFIG, pre)

    assert not X.isna().any().any(), "features must not contain NaN"
    assert len(X) == len(df)
    for expected in ["HR_current", "HR_mean_3h", "HR_delta_3h", "HR_slope_3h", "HR_missing"]:
        assert expected in cols


def test_rolling_does_not_use_future():
    # a future spike (100) must NOT affect an earlier row's rolling mean
    df = _single_patient([1, 2, 3, 100, 5])
    pre = Preprocessor(["HR"]).fit(df)
    X, _, _, _ = build_features(df, CONFIG, pre)

    # row index 1 (second timestep) mean over last 3h = mean([1, 2]) = 1.5
    assert np.isclose(X.loc[1, "HR_mean_3h"], 1.5)


def test_missing_indicator_flags_nan():
    df = _single_patient([80, np.nan, 84])
    pre = Preprocessor(["HR"]).fit(df)
    X, _, _, _ = build_features(df, CONFIG, pre)
    assert X.loc[1, "HR_missing"] == 1.0
    assert X.loc[0, "HR_missing"] == 0.0
