#!/usr/bin/env python3
"""Crash-proof, resumable overnight orchestrator for the 4-dataset Credit & Fraud Risk Benchmark.

Features:
  - Runs each (dataset, stage) inside an isolated subprocess to reclaim 100% RAM & Apple MPS memory
  - Skips any stage with a verified `.done.json` checkpoint (and resumes mid-stage via per-seed CSVs)
  - Retries failed stages automatically with exponential backoff and automatic MPS -> CPU fallback
  - Logs live progress to `logs/runner.log` and machine-readable state to `results/run_status.json`
  - Produces 4 self-contained publication PDFs in `reports/` + `reports/Cross_Dataset_Summary.csv`

Usage:
  python3 run_all.py --mode full              # Full 5-split overnight M5 Pro 64 GB run
  python3 run_all.py --mode fast              # 3-split faster run
  python3 run_all.py --mode smoke             # ~2-3 min end-to-end verification across all 4 datasets
  python3 run_all.py --datasets home_credit   # Run or resume a specific dataset
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from creditbench.config import DATASET_ORDER, DATASET_SPECS, RUN_CONFIGS, STAGE_ORDER
from creditbench.hardware import atomic_write_json, is_stage_done
from creditbench.report import compile_cross_dataset_summary
from creditbench.stages import run_stage


def _log(msg: str, log_file: Path):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _parse_args():
    ap = argparse.ArgumentParser(description="Multi-Dataset Leak-Free Credit & Fraud Risk Benchmark Runner")
    ap.add_argument("--mode", choices=tuple(RUN_CONFIGS.keys()), default="full", help="Execution preset (default: full)")
    ap.add_argument(
        "--datasets",
        default="all",
        help=f"Comma-separated dataset keys or 'all' (available: {', '.join(DATASET_ORDER)})",
    )
    ap.add_argument(
        "--stages",
        default="all",
        help=f"Comma-separated stages or 'all' (available: {', '.join(STAGE_ORDER)})",
    )
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data", help="Root directory containing dataset subfolders")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results", help="Directory for checkpointed stage outputs")
    ap.add_argument("--reports-dir", type=Path, default=ROOT / "reports", help="Directory for final 4 PDF reports")
    ap.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto", help="Preferred torch device")
    ap.add_argument("--max-retries", type=int, default=3, help="Automatic retry attempts per stage on error")
    ap.add_argument("--no-auto-download", action="store_true", help="Disable automatic zero-login dataset downloading")
    ap.add_argument("--force", action="store_true", help="Re-run stages even if .done.json exists")
    # Internal single-stage worker flags (used for subprocess isolation)
    ap.add_argument("--_worker-dataset", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_worker-stage", default=None, help=argparse.SUPPRESS)
    return ap.parse_args()


def _run_worker(args):
    cfg = RUN_CONFIGS[args.mode]
    run_stage(
        dataset_key=args._worker_dataset,
        stage_name=args._worker_stage,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        reports_dir=args.reports_dir,
        cfg=cfg,
        prefer_device=args.device,
        force=args.force,
    )


def _run_orchestrator(args):
    datasets = list(DATASET_ORDER) if args.datasets == "all" else [d.strip() for d in args.datasets.split(",") if d.strip()]
    stages = list(STAGE_ORDER) if args.stages == "all" else [s.strip() for s in args.stages.split(",") if s.strip()]

    for d in datasets:
        if d not in DATASET_SPECS:
            raise SystemExit(f"Unknown dataset '{d}'. Valid choices: {list(DATASET_SPECS.keys())}")
    for s in stages:
        if s not in STAGE_ORDER:
            raise SystemExit(f"Unknown stage '{s}'. Valid choices: {list(STAGE_ORDER)}")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    log_file = args.results_dir / "runner.log"
    status_file = args.results_dir / "run_status.json"

    # Automatically fetch any missing datasets from zero-login public mirrors unless disabled
    if not args.no_auto_download:
        from scripts.download_kaggle_data import ensure_datasets, has_dataset
        if any(not has_dataset(args.data_dir, d) for d in datasets):
            _log(f"Auto-downloading missing datasets into {args.data_dir} (zero login required)...", log_file)
            ensure_datasets(args.data_dir, datasets, check_only=False)

    status = json.loads(status_file.read_text()) if status_file.exists() else {}
    status.setdefault("runs", {})
    status["last_started"] = datetime.datetime.now().isoformat()
    status["mode"] = args.mode
    atomic_write_json(status, status_file)

    t_global = time.time()
    _log(
        f"START benchmark | mode={args.mode} | datasets={datasets} | stages={stages} | "
        f"device={args.device} | max_retries={args.max_retries}",
        log_file,
    )

    failures = []
    for ds_key in datasets:
        status["runs"].setdefault(ds_key, {})
        ds_failed = False

        for stage in stages:
            stage_dir = args.results_dir / ds_key / stage
            if not args.force and is_stage_done(stage_dir):
                _log(f"SKIP {ds_key}:{stage} (checkpoint verified)", log_file)
                status["runs"][ds_key][stage] = dict(state="done", skipped=True)
                atomic_write_json(status, status_file)
                continue

            if ds_failed and stage != "report":
                _log(f"SKIP {ds_key}:{stage} (prior stage failed for {ds_key})", log_file)
                status["runs"][ds_key][stage] = dict(state="skipped_due_to_prior_error")
                atomic_write_json(status, status_file)
                continue

            succeeded = False
            last_rc = None
            for attempt in range(1, args.max_retries + 1):
                # On retry >= 2, automatically fall back to CPU in case Apple MPS triggered a kernel/OOM error
                dev_try = "cpu" if (attempt >= 2 and args.device in ("auto", "mps")) else args.device
                _log(
                    f"RUN  {ds_key}:{stage} | attempt {attempt}/{args.max_retries} | device={dev_try}",
                    log_file,
                )
                t0 = time.time()
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--mode", args.mode,
                    "--data-dir", str(args.data_dir),
                    "--results-dir", str(args.results_dir),
                    "--reports-dir", str(args.reports_dir),
                    "--device", dev_try,
                    "--_worker-dataset", ds_key,
                    "--_worker-stage", stage,
                ]
                if args.force:
                    cmd.append("--force")

                env = os.environ.copy()
                env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
                env.setdefault("PYTHONUNBUFFERED", "1")
                env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
                env.setdefault("OMP_NUM_THREADS", "1")

                proc = subprocess.run(cmd, env=env)
                elapsed = round(time.time() - t0, 1)
                last_rc = proc.returncode
                if proc.returncode == 0:
                    _log(f"DONE {ds_key}:{stage} in {elapsed:.1f}s", log_file)
                    status["runs"][ds_key][stage] = dict(
                        state="done", attempts=attempt, device=dev_try, elapsed_sec=elapsed
                    )
                    atomic_write_json(status, status_file)
                    succeeded = True
                    break

                _log(
                    f"FAIL {ds_key}:{stage} (rc={proc.returncode}) after {elapsed:.1f}s "
                    f"[attempt {attempt}/{args.max_retries}]",
                    log_file,
                )
                if attempt < args.max_retries:
                    backoff = min(30, 3 * attempt)
                    _log(f"WAIT {backoff}s before retry (switching to CPU fallback if MPS failed)...", log_file)
                    time.sleep(backoff)

            if not succeeded:
                ds_failed = True
                failures.append((ds_key, stage, last_rc))
                status["runs"][ds_key][stage] = dict(state="failed", last_rc=last_rc, attempts=args.max_retries)
                atomic_write_json(status, status_file)

    # Compile cross-dataset summary CSV across all completed datasets
    summary_csv = compile_cross_dataset_summary(args.reports_dir, args.results_dir, datasets)
    total_min = (time.time() - t_global) / 60.0
    _log(f"SUMMARY CSV written to {summary_csv}", log_file)
    _log("PDF REPORTS:", log_file)
    for d in datasets:
        p = args.reports_dir / DATASET_SPECS[d].pdf_filename
        state = f"OK ({p.stat().st_size / 1024:.1f} KB)" if p.exists() else "MISSING"
        _log(f"  - {p.name:44s} : {state}", log_file)

    status["last_finished"] = datetime.datetime.now().isoformat()
    status["total_minutes"] = round(total_min, 2)
    status["failures"] = [dict(dataset=d, stage=s, rc=rc) for d, s, rc in failures]
    atomic_write_json(status, status_file)

    if failures:
        _log(f"FINISHED with {len(failures)} failure(s) in {total_min:.2f} min: {failures}", log_file)
        sys.exit(1)
    _log(f"ALL COMPLETE with ZERO failures in {total_min:.2f} min!", log_file)


if __name__ == "__main__":
    args = _parse_args()
    if args._worker_dataset and args._worker_stage:
        _run_worker(args)
    else:
        _run_orchestrator(args)
