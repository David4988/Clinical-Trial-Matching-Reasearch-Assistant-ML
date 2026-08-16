#!/usr/bin/env python3
"""Inspect a dataset BEFORE training and write an audit to reports/.

    python scripts/inspect_dataset.py --data data/samples/synthetic_setA
    python scripts/inspect_dataset.py --data data/raw/training_setA

Reports what the data ACTUALLY contains (columns, dtypes, missingness, sampling,
label balance, per-patient counts) and where it differs from the application's
conceptual schema. It does not infer clinical meaning or invent columns.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.loader import load_psv_dataset  # noqa: E402
from src.data.validator import audit_dataset  # noqa: E402
from src.utils.logging_utils import load_yaml, save_json, timestamp  # noqa: E402


def _render_markdown(audit: dict) -> str:
    lines = ["# Dataset audit", ""]
    lines.append(f"- Dataset: **{audit['dataset_name']}**")
    lines.append(f"- Patients: **{audit.get('n_patients')}**")
    lines.append(f"- Rows: **{audit['n_rows']}**")
    lines.append(f"- Columns: **{audit['n_columns']}**")

    opp = audit.get("observations_per_patient")
    if opp:
        lines.append(
            f"- Observations/patient: min {opp['min']}, median {opp['median']}, "
            f"mean {opp['mean']}, max {opp['max']}"
        )

    lab = audit.get("label", {})
    if "positive_rows" in lab:
        lines += [
            "",
            "## Label",
            f"- Column: `{lab['column']}`",
            f"- Positive rows: {lab['positive_rows']} / {lab['positive_rows'] + lab['negative_rows']}"
            f" ({lab.get('positive_fraction')})",
        ]
        if "positive_patients" in lab:
            lines.append(
                f"- Positive patients: {lab['positive_patients']} / {lab['total_patients']}"
            )

    lines += ["", "## Available features"]
    lines.append(f"- Vitals: {audit['available_vitals']}")
    lines.append(f"- Labs ({len(audit['available_labs'])}): {audit['available_labs']}")
    lines.append(f"- Demographics: {audit['available_demographics']}")

    lines += ["", "## Sampling"]
    lines.append(f"- {audit['sampling'].get('note', '')}")
    if audit["sampling"].get("median_step") is not None:
        lines.append(f"- Median step: {audit['sampling']['median_step']}")

    lines += ["", "## Missingness (top 15 columns)"]
    lines.append("| column | missing fraction |")
    lines.append("| --- | --- |")
    for i, (col, frac) in enumerate(audit["missingness_fraction"].items()):
        if i >= 15:
            break
        lines.append(f"| {col} | {frac} |")

    lines += ["", "## Conceptual-schema mapping (gaps)"]
    lines.append("| concept | present | maps to |")
    lines.append("| --- | --- | --- |")
    for concept, info in audit["conceptual_schema_mapping"].items():
        if concept.startswith("_"):
            continue
        lines.append(
            f"| {concept} | {info['present']} | {info['maps_to']} |"
        )
    lines.append("")
    lines.append(f"> {audit['conceptual_schema_mapping']['_note']}")

    lines += ["", "## Data-quality flags"]
    for flag in audit["data_quality_flags"]:
        lines.append(f"- {flag}")

    lines += ["", "## Feasible-horizon notes", audit["feasible_horizon_notes"], ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="directory of .psv files")
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "baseline.yaml"))
    ap.add_argument("--out", default=str(REPO_ROOT / "reports"))
    ap.add_argument("--max-patients", type=int, default=None)
    args = ap.parse_args()

    config = load_yaml(args.config)
    print(f"Loading dataset from: {args.data}")
    df = load_psv_dataset(args.data, max_patients=args.max_patients)
    audit = audit_dataset(df, config)

    ts = timestamp()
    out_dir = Path(args.out)
    json_path = out_dir / f"dataset_audit_{ts}.json"
    md_path = out_dir / f"dataset_audit_{ts}.md"
    save_json(audit, json_path)
    md_path.write_text(_render_markdown(audit))

    print("\n--- Audit summary ---")
    print(f"patients={audit.get('n_patients')}  rows={audit['n_rows']}  columns={audit['n_columns']}")
    if "positive_rows" in audit.get("label", {}):
        print(
            f"label positives={audit['label']['positive_rows']} "
            f"fraction={audit['label'].get('positive_fraction')}"
        )
    for flag in audit["data_quality_flags"]:
        print(f"  - {flag}")
    print(f"\nSaved: {json_path}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
