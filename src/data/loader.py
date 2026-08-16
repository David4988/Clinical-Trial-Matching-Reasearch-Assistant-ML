"""Load PhysioNet 2019 ``.psv`` files into a single long-format DataFrame.

Each PhysioNet patient is one pipe-separated file with one row per hour. We add a
``patient_id`` column (from the file name) and concatenate all patients.

If the data is missing we fail LOUDLY with an actionable message rather than
silently returning an empty frame.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the expected dataset directory / files are missing."""


def _find_psv_files(data_dir: Path) -> list[Path]:
    """Return all ``*.psv`` files under ``data_dir`` (searched recursively)."""
    return sorted(data_dir.rglob("*.psv"))


def load_psv_dataset(
    data_dir: str | Path,
    max_patients: int | None = None,
) -> pd.DataFrame:
    """Load a directory of PhysioNet ``.psv`` files into one long DataFrame.

    Parameters
    ----------
    data_dir:
        Directory containing ``pNNNNNN.psv`` files (searched recursively, so a
        parent folder holding ``training_setA/`` also works).
    max_patients:
        If given, only the first N patient files are loaded (used by quick mode).

    Returns
    -------
    DataFrame with all original columns plus a ``patient_id`` string column,
    sorted by ``patient_id`` and (if present) the time column ``ICULOS``.
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise DatasetNotFoundError(
            f"Data directory not found: {data_dir}\n"
            "  -> Generate the synthetic sample:  python scripts/make_synthetic_sample.py\n"
            "  -> Or download PhysioNet 2019:      python scripts/download_data.py --set A --limit 500"
        )

    files = _find_psv_files(data_dir)
    if not files:
        raise DatasetNotFoundError(
            f"No .psv files found under: {data_dir}\n"
            "  -> Generate the synthetic sample:  python scripts/make_synthetic_sample.py\n"
            "  -> Or download PhysioNet 2019:      python scripts/download_data.py --set A --limit 500"
        )

    if max_patients is not None:
        files = files[:max_patients]

    frames = []
    for path in files:
        # PhysioNet files use '|' as the separator and 'NaN' for missing values.
        df = pd.read_csv(path, sep="|", na_values=["NaN"])
        df["patient_id"] = path.stem  # e.g. 'p000001'
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    sort_cols = ["patient_id"]
    if "ICULOS" in data.columns:
        sort_cols.append("ICULOS")
    data = data.sort_values(sort_cols).reset_index(drop=True)
    return data
