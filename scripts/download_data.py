#!/usr/bin/env python3
"""Obtain the PhysioNet 2019 Sepsis Challenge dataset (public, no credentials).

    python scripts/download_data.py --set A --limit 500   # small subset (laptops)
    python scripts/download_data.py --set A               # full training set A
    python scripts/download_data.py --set B
    python scripts/download_data.py --synthetic           # tiny fake sample instead

The data are per-patient pipe-separated files hosted at physionet.org. This
script lists the public directory index and downloads ``p*.psv`` files into
``data/raw/training_set<A|B>/``. On any network failure it prints the official
manual instructions rather than pretending to succeed.
"""
from __future__ import annotations

import argparse
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

BASE = "https://physionet.org/files/challenge-2019/1.0.0/training"
MANUAL_INSTRUCTIONS = f"""
Could not download automatically. Get the data manually:

  1. Open:  https://physionet.org/content/challenge-2019/1.0.0/
  2. Download 'training_setA' (and optionally 'training_setB'), or use wget:

       wget -r -N -c -np -nH --cut-dirs=4 \\
         {BASE}/training_setA/ -P data/raw/

  3. Ensure the layout looks like:

       data/raw/training_setA/p000001.psv
       data/raw/training_setA/p000002.psv
       ...

Then run:  python scripts/inspect_dataset.py --data data/raw/training_setA
"""


def _list_psv_files(index_url: str) -> list[str]:
    with urllib.request.urlopen(index_url, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    names = re.findall(r'href="(p\d+\.psv)"', html)
    # de-duplicate while preserving order
    return list(dict.fromkeys(names))


def download_set(which: str, limit: int | None, out_root: Path) -> int:
    index_url = f"{BASE}/training_set{which}/"
    out_dir = out_root / f"training_set{which}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Listing files at {index_url} ...")
    files = _list_psv_files(index_url)
    if not files:
        raise RuntimeError("directory index returned no .psv files")
    if limit is not None:
        files = files[:limit]
    print(f"Downloading {len(files)} files -> {out_dir}")

    done = 0
    for i, name in enumerate(files, 1):
        dest = out_dir / name
        if dest.exists() and dest.stat().st_size > 0:
            done += 1
            continue
        urllib.request.urlretrieve(f"{index_url}{name}", dest)
        done += 1
        if i % 200 == 0 or i == len(files):
            print(f"  {i}/{len(files)}")
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", dest="which", choices=["A", "B"], default="A")
    ap.add_argument("--limit", type=int, default=None,
                    help="download only the first N patient files (recommended on laptops)")
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "raw"))
    ap.add_argument("--synthetic", action="store_true",
                    help="generate the tiny synthetic sample instead of downloading")
    args = ap.parse_args()

    if args.synthetic:
        from scripts.make_synthetic_sample import DEFAULT_OUT, generate_synthetic

        out = generate_synthetic(DEFAULT_OUT)
        print(f"Synthetic sample ready at: {out}")
        return

    out_root = Path(args.out)
    try:
        n = download_set(args.which, args.limit, out_root)
    except (urllib.error.URLError, RuntimeError, OSError) as exc:
        print(f"\n[ERROR] {exc}")
        print(MANUAL_INSTRUCTIONS)
        sys.exit(1)

    dest = out_root / f"training_set{args.which}"
    print(f"\nDone. {n} files in {dest}")
    print(f"Next:  python scripts/inspect_dataset.py --data {dest}")


if __name__ == "__main__":
    main()
