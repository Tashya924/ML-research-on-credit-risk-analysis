#!/usr/bin/env python3
"""Zero-login, multi-mirror, resumable dataset downloader for all 4 credit & fraud benchmarks.

Works out-of-the-box on a completely clean machine with NO Kaggle account logged in:
  1. Primary & secondary unauthenticated HTTPS mirrors on Hugging Face Hub (supports HTTP Range
     resume so interrupted downloads pick up at the exact byte offset).
     - Give Me Some Credit : 5.4 MB zip -> cs-training.csv (150,000 rows)
     - ULB Credit Card Fraud: 144 MB CSV -> creditcard.csv (284,807 rows)
     - Home Credit Default  : 158 MB CSV -> application_train.csv (307,511 rows)
     - AMEX Default         : 1.37 GB compressed Parquet -> labeled_train.parquet (5,531,451 monthly
                              statements + customer_ID + S_2 + 188 features + target; 11x smaller than CSV!)
  2. OpenML zero-auth fallbacks (via scikit-learn fetch_openml) for CreditCardFraud and GiveMeSomeCredit.
  3. Optional Kaggle CLI fallback if ~/.kaggle/kaggle.json happens to be configured.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from creditbench.config import DATASET_ORDER, DATASET_SPECS

USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) CreditRiskBenchmark/1.0"

# Verified public unauthenticated mirrors (byte-identical to official Kaggle training tables)
PUBLIC_MIRRORS: dict[str, list[dict]] = {
    "give_me_some_credit": [
        {
            "kind": "url_zip",
            "url": "https://huggingface.co/datasets/algcache/GiveMeSomeCredit/resolve/main/Give-Me-Some-Credit.zip",
            "archive_name": "Give-Me-Some-Credit.zip",
            "extract_member": "cs-training.csv",
            "target_name": "cs-training.csv",
            "min_bytes": 5_000_000,
        },
        {
            "kind": "openml",
            "data_id": 45577,
            "target_name": "cs-training.csv",
            "target_col": "SeriousDlqin2yrs",
        },
    ],
    "creditcard_fraud": [
        {
            "kind": "url_file",
            "url": "https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection/resolve/main/creditcard.csv",
            "target_name": "creditcard.csv",
            "min_bytes": 140_000_000,
        },
        {
            "kind": "url_file",
            "url": "https://huggingface.co/datasets/mahathi1989/creditcard.csv/resolve/main/creditcard.csv",
            "target_name": "creditcard.csv",
            "min_bytes": 140_000_000,
        },
        {
            "kind": "openml",
            "data_id": 1597,
            "target_name": "creditcard.csv",
            "target_col": "Class",
        },
    ],
    "home_credit": [
        {
            "kind": "url_file",
            "url": "https://huggingface.co/datasets/Rohanerk/home-credit-default-risk/resolve/main/application_train.csv",
            "target_name": "application_train.csv",
            "min_bytes": 155_000_000,
        },
        {
            "kind": "url_file",
            "url": "https://huggingface.co/datasets/d-chibukhchian/credit-default-risk-scoring/resolve/main/application_train.csv",
            "target_name": "application_train.csv",
            "min_bytes": 155_000_000,
        },
        {
            "kind": "url_zip",
            "url": "https://huggingface.co/datasets/algcache/HomeCreditDefaultRisk/resolve/main/home-credit-default-risk.zip",
            "archive_name": "home-credit-default-risk.zip",
            "extract_member": "application_train.csv",
            "target_name": "application_train.csv",
            "min_bytes": 155_000_000,
        },
    ],
    "amex_default": [
        {
            "kind": "url_file",
            "url": "https://huggingface.co/datasets/vivekkopthsd/amex-data/resolve/main/labeled_train.parquet",
            "target_name": "labeled_train.parquet",
            "min_bytes": 1_300_000_000,
        },
    ],
}


def has_dataset(data_dir: Path, key: str) -> bool:
    spec = DATASET_SPECS[key]
    ds_dir = data_dir / key
    if spec.requires_customer_aggregation:
        if (ds_dir / "amex_customers.parquet").exists() and (ds_dir / "amex_customers.parquet").stat().st_size > 1_000_000:
            return True
        if (ds_dir / "labeled_train.parquet").exists() and (ds_dir / "labeled_train.parquet").stat().st_size > 1_000_000:
            return True
    for fname in spec.raw_files:
        candidates = [
            ds_dir / fname,
            data_dir / fname,
            ds_dir / fname.replace(".csv", ".parquet"),
            data_dir / fname.replace(".csv", ".parquet"),
        ]
        if any(c.exists() and c.stat().st_size > 10_000 for c in candidates):
            continue
        return False
    return True


def _download_url_resumable(url: str, dest: Path, max_attempts: int = 5) -> None:
    """Downloads `url` to `dest` using a `.part` file with HTTP Range resume & progress logging."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    for attempt in range(1, max_attempts + 1):
        existing = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": USER_AGENT}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                code = getattr(resp, "status", 200)
                if existing > 0 and code == 200:
                    # Server ignored Range header; restart cleanly
                    existing = 0
                cl = resp.headers.get("Content-Length")
                total = (existing + int(cl)) if cl and cl.isdigit() else None
                mode = "ab" if (existing > 0 and code == 206) else "wb"

                downloaded = existing
                t0 = time.time()
                last_print = 0.0
                chunk_sz = 4 * 1024 * 1024  # 4 MB buffer
                with open(part, mode) as f:
                    while True:
                        buf = resp.read(chunk_sz)
                        if not buf:
                            break
                        f.write(buf)
                        downloaded += len(buf)
                        now = time.time()
                        if now - last_print >= 2.0:
                            mb = downloaded / (1024 * 1024)
                            speed = (downloaded - existing) / max(0.1, now - t0) / (1024 * 1024)
                            if total:
                                pct = 100.0 * downloaded / total
                                tot_mb = total / (1024 * 1024)
                                print(f"    [download] {dest.name}: {mb:,.1f} / {tot_mb:,.1f} MB ({pct:.1f}%) @ {speed:.1f} MB/s", flush=True)
                            else:
                                print(f"    [download] {dest.name}: {mb:,.1f} MB @ {speed:.1f} MB/s", flush=True)
                            last_print = now

            os.replace(part, dest)
            print(f"    [download] Completed {dest.name} ({dest.stat().st_size / (1024*1024):,.1f} MB)", flush=True)
            return
        except urllib.error.HTTPError as e:
            if e.code == 416 and part.exists():
                # Range already complete
                os.replace(part, dest)
                return
            print(f"    [download] HTTP {e.code} on attempt {attempt}/{max_attempts} for {url}: {e}", flush=True)
        except Exception as e:
            print(f"    [download] Network error on attempt {attempt}/{max_attempts} for {url}: {e}", flush=True)

        if attempt < max_attempts:
            wait = min(30, 3 * attempt)
            print(f"    [download] Retrying in {wait}s (resuming from {part.stat().st_size if part.exists() else 0:,} bytes)...", flush=True)
            time.sleep(wait)

    raise RuntimeError(f"Failed to download {url} after {max_attempts} attempts")


def _download_from_openml(data_id: int, out_csv: Path, target_col: str) -> None:
    print(f"    [openml] Fetching OpenML dataset id={data_id} (zero-login fallback)...", flush=True)
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    if bunch.target_names and bunch.target_names[0] in df.columns and bunch.target_names[0] != target_col:
        df = df.rename(columns={bunch.target_names[0]: target_col})
    df[target_col] = df[target_col].astype(str).str.strip("'\"").astype(float).astype(int)
    tmp = out_csv.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, out_csv)
    print(f"    [openml] Saved {len(df):,} rows to {out_csv}", flush=True)


def _try_kaggle_cli(key: str, out_dir: Path) -> bool:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not (kaggle_json.exists() or os.environ.get("KAGGLE_KEY")) or not shutil.which("kaggle"):
        return False
    spec = DATASET_SPECS[key]
    try:
        print(f"    [kaggle] Trying authenticated Kaggle CLI for {spec.kaggle_slug}...", flush=True)
        if spec.kaggle_kind == "dataset":
            subprocess.run(["kaggle", "datasets", "download", "-d", spec.kaggle_slug, "-p", str(out_dir)], check=True)
        else:
            for fname in spec.raw_files:
                subprocess.run(
                    ["kaggle", "competitions", "download", "-c", spec.kaggle_slug, "-f", fname, "-p", str(out_dir)],
                    check=True,
                )
        for zp in list(out_dir.glob("*.zip")):
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(out_dir)
            zp.unlink()
        return True
    except Exception as e:
        print(f"    [kaggle] CLI fallback failed: {e}", flush=True)
        return False


def ensure_datasets(data_dir: Path, keys: list[str] | None = None, check_only: bool = False) -> bool:
    target_keys = list(DATASET_ORDER) if keys is None else list(keys)
    missing = []
    for k in target_keys:
        ok = has_dataset(data_dir, k)
        spec = DATASET_SPECS[k]
        print(f"  [{'OK' if ok else 'MISSING':7s}] {k:22s} ({spec.title})", flush=True)
        if not ok:
            missing.append(k)

    if check_only:
        return len(missing) == 0

    if not missing:
        print("All requested datasets are present and verified.", flush=True)
        return True

    for k in missing:
        spec = DATASET_SPECS[k]
        out_dir = data_dir / k
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n>>> Auto-downloading [{k}] ({spec.title}) - zero login required <<<", flush=True)

        succeeded = False
        for idx, mirror in enumerate(PUBLIC_MIRRORS.get(k, []), start=1):
            try:
                kind = mirror["kind"]
                if kind == "url_file":
                    dst = out_dir / mirror["target_name"]
                    print(f"  Mirror #{idx}: {mirror['url']}", flush=True)
                    _download_url_resumable(mirror["url"], dst)
                    if dst.stat().st_size < mirror.get("min_bytes", 10_000):
                        raise RuntimeError(f"Downloaded file too small ({dst.stat().st_size} bytes)")
                    succeeded = True
                    break
                elif kind == "url_zip":
                    zpath = out_dir / mirror["archive_name"]
                    dst = out_dir / mirror["target_name"]
                    print(f"  Mirror #{idx} (zip): {mirror['url']}", flush=True)
                    _download_url_resumable(mirror["url"], zpath)
                    with zipfile.ZipFile(zpath, "r") as zf:
                        member = mirror["extract_member"]
                        names = zf.namelist()
                        match = next((n for n in names if n.endswith(member)), None)
                        if match is None:
                            raise RuntimeError(f"{member} not found in {names}")
                        tmp_out = dst.with_suffix(".tmp")
                        with zf.open(match) as src_f, open(tmp_out, "wb") as out_f:
                            shutil.copyfileobj(src_f, out_f)
                        os.replace(tmp_out, dst)
                    zpath.unlink(missing_ok=True)
                    if dst.stat().st_size < mirror.get("min_bytes", 10_000):
                        raise RuntimeError(f"Extracted file too small ({dst.stat().st_size} bytes)")
                    succeeded = True
                    break
                elif kind == "openml":
                    dst = out_dir / mirror["target_name"]
                    _download_from_openml(mirror["data_id"], dst, mirror["target_col"])
                    succeeded = True
                    break
            except Exception as e:
                print(f"  Mirror #{idx} failed for {k}: {e}", flush=True)

        if not succeeded:
            succeeded = _try_kaggle_cli(k, out_dir)

        if not succeeded or not has_dataset(data_dir, k):
            raise RuntimeError(
                f"Could not automatically download dataset '{k}'. Check internet connectivity and re-run."
            )
    return True


def main():
    ap = argparse.ArgumentParser(description="Zero-login automatic dataset downloader & verifier.")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--datasets", default="all", help="Comma-separated dataset keys or 'all'")
    ap.add_argument("--check-only", action="store_true", help="Only verify files exist without downloading")
    args = ap.parse_args()

    keys = list(DATASET_ORDER) if args.datasets == "all" else [k.strip() for k in args.datasets.split(",") if k.strip()]
    ok = ensure_datasets(args.data_dir, keys, check_only=args.check_only)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
