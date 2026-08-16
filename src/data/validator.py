"""Dataset auditing / validation.

Produces a structured audit describing what the dataset actually contains. It
makes no clinical claims and never invents columns. It also reports where the
real dataset DIFFERS from the application's conceptual schema.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# The application's conceptual record (target architecture, NOT a mandatory
# dataset schema). We check which of these concepts the real data supports.
CONCEPTUAL_SCHEMA = {
    "patient_id": "patient identifier",
    "trial_id": "clinical trial identifier",
    "timestamp": "wall-clock timestamp",
    "dose.drug_id": "administered drug id",
    "dose.dose_number": "dose sequence number",
    "dose.time_since_dose_hours": "hours since last dose",
    "vitals.heart_rate": "heart rate",
    "vitals.systolic_bp": "systolic blood pressure",
    "vitals.diastolic_bp": "diastolic blood pressure",
    "vitals.spo2": "oxygen saturation",
    "vitals.temperature": "body temperature",
    "vitals.respiratory_rate": "respiratory rate",
    "labs": "laboratory results",
    "symptoms": "reported symptoms",
    "adverse_events": "adverse events",
}

# How PhysioNet 2019 columns map onto conceptual vital fields (verified names).
PHYSIONET_VITAL_MAP = {
    "vitals.heart_rate": "HR",
    "vitals.spo2": "O2Sat",
    "vitals.temperature": "Temp",
    "vitals.systolic_bp": "SBP",
    "vitals.diastolic_bp": "DBP",
    "vitals.respiratory_rate": "Resp",
}


def _missingness(df: pd.DataFrame) -> dict[str, float]:
    frac = df.isna().mean().sort_values(ascending=False)
    return {col: round(float(v), 4) for col, v in frac.items()}


def _dtypes(df: pd.DataFrame) -> dict[str, str]:
    return {c: str(t) for c, t in df.dtypes.items()}


def audit_dataset(df: pd.DataFrame, config: dict) -> dict:
    """Return a machine-readable audit dict for ``df``.

    Parameters mirror the PhysioNet layout but degrade gracefully if a column is
    absent (e.g. on synthetic samples or other datasets).
    """
    ds = config.get("dataset", {})
    id_col = "patient_id"
    time_col = ds.get("time_column")
    label_col = ds.get("label_column")

    audit: dict = {}
    audit["dataset_name"] = ds.get("name", "unknown")
    audit["n_rows"] = int(len(df))
    audit["n_columns"] = int(df.shape[1])
    audit["columns"] = list(df.columns)
    audit["dtypes"] = _dtypes(df)
    audit["missingness_fraction"] = _missingness(df)

    # Patients ----------------------------------------------------------------
    if id_col in df.columns:
        counts = df.groupby(id_col).size()
        audit["n_patients"] = int(counts.shape[0])
        audit["observations_per_patient"] = {
            "min": int(counts.min()),
            "median": float(counts.median()),
            "mean": round(float(counts.mean()), 2),
            "max": int(counts.max()),
        }
    else:
        audit["n_patients"] = None

    # Time / sampling ---------------------------------------------------------
    if time_col and time_col in df.columns:
        per_patient_step = (
            df.sort_values([id_col, time_col])
            .groupby(id_col)[time_col]
            .diff()
            .dropna()
        )
        audit["time_column"] = time_col
        audit["sampling"] = {
            "median_step": (
                float(per_patient_step.median()) if len(per_patient_step) else None
            ),
            "note": "step is the difference in the time column between consecutive "
            "rows of the same patient; for PhysioNet ICULOS this is ~1 hour.",
        }
    else:
        audit["time_column"] = None
        audit["sampling"] = {"note": "no time column configured/found"}

    # Labels ------------------------------------------------------------------
    if label_col and label_col in df.columns:
        vc = df[label_col].value_counts(dropna=False)
        pos = int(vc.get(1, 0))
        neg = int(vc.get(0, 0))
        total = pos + neg
        audit["label"] = {
            "column": label_col,
            "value_counts": {str(k): int(v) for k, v in vc.items()},
            "positive_rows": pos,
            "negative_rows": neg,
            "positive_fraction": round(pos / total, 4) if total else None,
        }
        if id_col in df.columns:
            patient_pos = df.groupby(id_col)[label_col].max()
            audit["label"]["positive_patients"] = int((patient_pos == 1).sum())
            audit["label"]["total_patients"] = int(patient_pos.shape[0])
    else:
        audit["label"] = {"column": label_col, "note": "label column not found"}

    # Feature-group inventory -------------------------------------------------
    audit["available_vitals"] = [c for c in ds.get("vitals", []) if c in df.columns]
    audit["available_labs"] = [c for c in ds.get("labs", []) if c in df.columns]
    audit["available_demographics"] = [
        c for c in ds.get("demographics", []) if c in df.columns
    ]

    # Conceptual-schema gap ---------------------------------------------------
    audit["conceptual_schema_mapping"] = _conceptual_gap(df)

    # Obvious data-quality flags ----------------------------------------------
    audit["data_quality_flags"] = _quality_flags(df, audit)

    audit["feasible_horizon_notes"] = _horizon_notes(audit)
    return audit


def _conceptual_gap(df: pd.DataFrame) -> dict:
    mapping = {}
    for concept in CONCEPTUAL_SCHEMA:
        real = PHYSIONET_VITAL_MAP.get(concept)
        if real and real in df.columns:
            mapping[concept] = {"present": True, "maps_to": real}
        elif concept == "patient_id" and "patient_id" in df.columns:
            mapping[concept] = {"present": True, "maps_to": "patient_id"}
        elif concept == "labs":
            mapping[concept] = {
                "present": True,
                "maps_to": "26 PhysioNet lab columns (very sparse)",
            }
        else:
            mapping[concept] = {"present": False, "maps_to": None}
    mapping["_note"] = (
        "dose.*, trial_id, wall-clock timestamp, symptoms and adverse_events do NOT "
        "exist in PhysioNet 2019. They must not be fabricated. ICULOS is a relative "
        "hour index, not a wall-clock timestamp."
    )
    return mapping


def _quality_flags(df: pd.DataFrame, audit: dict) -> list[str]:
    flags = []
    miss = audit["missingness_fraction"]
    very_sparse = [c for c, v in miss.items() if v > 0.9]
    if very_sparse:
        flags.append(
            f"{len(very_sparse)} columns are >90% missing (e.g. {very_sparse[:5]})"
        )
    if audit.get("label", {}).get("positive_fraction") is not None:
        pf = audit["label"]["positive_fraction"]
        if pf is not None and pf < 0.05:
            flags.append(
                f"strong class imbalance: positive fraction = {pf} "
                "(use AUPRC / recall, not accuracy)"
            )
    const_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if const_cols:
        flags.append(f"constant/near-constant columns: {const_cols[:5]}")
    if not flags:
        flags.append("no obvious structural issues detected")
    return flags


def _horizon_notes(audit: dict) -> str:
    step = audit.get("sampling", {}).get("median_step")
    if step:
        return (
            f"Median sampling step is ~{step} time-unit(s) per row. With hourly data, "
            "feasible prediction horizons are multiples of 1 hour. PhysioNet's "
            "SepsisLabel already marks the 6h pre-onset window, so 'current-label' "
            "prediction is a sound baseline; custom horizons can be derived via "
            "target.strategy=horizon."
        )
    return "Sampling step unknown; confirm temporal resolution before choosing a horizon."
