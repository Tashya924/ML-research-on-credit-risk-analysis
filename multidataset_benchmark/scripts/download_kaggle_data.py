#!/usr/bin/env python3
"""Downloads and verifies all 4 Kaggle datasets using the official Kaggle CLI.

Prerequisites:
  1. Place your Kaggle API token at ~/.kaggle/kaggle.json (chmod 600 ~/.kaggle/kaggle.json)
  2. Accept competition rules once on kaggle.com for the 3 competitions:
       - https://www.kaggle.com/c/GiveMeSomeCredit/rules
       - https://www.kaggle.com/c/home-credit-default-risk/rules
       - https://www.kaggle.com/competitions/amex-default-prediction/rules
"""

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from creditbench.config import DATASET_ORDER, DATASET_SPECS


def _has_dataset(data_dir: Path, key: str) -> bool:
    spec = DATASET_SPECS[key]
    ds_dir = data_dir / key
    if spec.requires_customer_aggregation and (ds_dir / "amex_customers.parquet").exists():
        return True
    for fname in spec.raw_files:
        candidates = [
            ds_dir / fname,
            data_dir / fname,
            ds_dir / fname.replace(".csv", ".parquet"),
            data_dir / fname.replace(".csv", ".parquet"),
        ]
        if not any(c.exists() for c in candidates):
            return False
    return True


def _unzip_all(folder: Path):
    for zp in list(folder.glob("*.zip")):
        print(f"  Extracting {zp.name}...", flush=True)
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(folder)
        zp.unlink()


def main():
    ap = argparse.ArgumentParser(description="Download and verify all 4 Kaggle datasets.")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--datasets", default="all", help="Comma-separated dataset keys or 'all'")
    ap.add_argument("--check-only", action="store_true", help="Only verify files exist without downloading")
    args = ap.parse_args()

    keys = list(DATASET_ORDER) if args.datasets == "all" else [k.strip() for k in args.datasets.split(",")]
    missing = []
    for k in keys:
        ok = _has_dataset(args.data_dir, k)
        spec = DATASET_SPECS[k]
        print(f"  [{'OK' if ok else 'MISSING':7s}] {k:22s} -> {spec.raw_files} ({spec.kaggle_url})")
        if not ok:
            missing.append(k)

    if args.check_only:
        sys.exit(0 if not missing else 1)

    if not missing:
        print("\nAll datasets already present!")
        return

    if not shutil.which("kaggle"):
        raise SystemExit("Kaggle CLI not found. Install it with `pip install kaggle` and configure ~/.kaggle/kaggle.json.")

    for k in missing:
        spec = DATASET_SPECS[k]
        out_dir = args.data_dir / k
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nDownloading {spec.title} ({spec.kaggle_slug}) into {out_dir}...", flush=True)
        if spec.kaggle_kind == "dataset":
            subprocess.run(["kaggle", "datasets", "download", "-d", spec.kaggle_slug, "-p", str(out_dir)], check=True)
        else:
            # Download only the required training files (avoids pulling ~33 GB unused AMEX test_data.csv!)
            for fname in spec.raw_files:
                print(f"  Fetching {fname}...", flush=True)
                subprocess.run(
                    ["kaggle", "competitions", "download", "-c", spec.kaggle_slug, "-f", fname, "-p", str(out_dir)],
                    check=True,
                )
        _unzip_all(out_dir)
        if not _has_dataset(args.data_dir, k):
            print(f"WARNING: Expected files {spec.raw_files} still not found in {out_dir}. Check extracted archive.")


if __name__ == "__main__":
    main()
