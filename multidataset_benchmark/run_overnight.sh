#!/usr/bin/env bash
# =====================================================================================
# Single-Command Unattended Overnight Launcher (Optimized for Apple M5 Pro 64 GB)
# - Prevents macOS sleep via `caffeinate -dimsu`
# - Bootstraps local `.venv` and dependencies automatically on first run
# - Resumes seamlessly from the exact last completed checkpoint if interrupted
# =====================================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

mkdir -p logs results reports data

if [[ ! -d ".venv" ]]; then
  echo "[setup] Creating Python virtual environment in .venv..."
  python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "[setup] Verifying Python dependencies..."
python3 -m pip install --upgrade -q pip
python3 -m pip install -q -r requirements.txt

# Verify datasets exist (unless user passed --data-dir pointing elsewhere)
if [[ "$*" != *"--data-dir"* ]]; then
  echo "[check] Checking Kaggle dataset files in $ROOT/data ..."
  python3 scripts/download_kaggle_data.py --check-only || {
    echo ""
    echo "Some Kaggle datasets are missing in $ROOT/data."
    echo "Download them automatically (after setting ~/.kaggle/kaggle.json) via:"
    echo "  source .venv/bin/activate && python3 scripts/download_kaggle_data.py"
    echo "Or see README.md for manual placement."
    exit 1
  }
fi

export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1

LOG_PATH="$ROOT/logs/overnight_$(date +%Y%m%d_%H%M%S).log"
echo "[run] Launching unattended benchmark (logging to $LOG_PATH)..."
echo "[run] macOS sleep prevention active via caffeinate -dimsu."

if command -v caffeinate >/dev/null 2>&1; then
  caffeinate -dimsu python3 run_all.py --mode full "$@" 2>&1 | tee -a "$LOG_PATH"
else
  python3 run_all.py --mode full "$@" 2>&1 | tee -a "$LOG_PATH"
fi
