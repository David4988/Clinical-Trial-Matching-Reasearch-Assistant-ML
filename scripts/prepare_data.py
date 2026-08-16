#!/usr/bin/env python3
"""Build and cache the train/test design matrices to data/processed/.

    python scripts/prepare_data.py --data data/samples/synthetic_setA --mode quick

Runs load -> patient-level split -> preprocess -> temporal features and saves the
result as a single joblib file so train.py / evaluate.py can reuse it without
recomputing. train.py also builds datasets on its own, so this step is optional.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import build_datasets  # noqa: E402
from src.utils.logging_utils import load_yaml  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "data" / "processed" / "dataset.joblib"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "baseline.yaml"))
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    config = load_yaml(args.config)
    print(f"Building datasets from {args.data} (mode={args.mode}) ...")
    data = build_datasets(config, args.data, mode=args.mode)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(data, out)

    m = data["meta"]
    print(
        f"patients: total={m['n_patients_total']} train={m['n_patients_train']} "
        f"test={m['n_patients_test']}"
    )
    print(f"rows: train={m['n_rows_train']} test={m['n_rows_test']} features={m['n_features']}")
    print(f"Saved processed dataset -> {out}")


if __name__ == "__main__":
    main()
