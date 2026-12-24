#!/usr/bin/env bash
# =====================================================================================
# Zero-Preload, Zero-Login Unattended Overnight Launcher (Apple M5 Pro 64 GB)
#
# Designed to run on a completely clean Mac with NOTHING preloaded and NO accounts logged in:
#   1. Finds Python 3.10-3.12; if absent (e.g. bare macOS), auto-downloads local `uv` (no sudo,
#      no Homebrew) into `.bin/` and provisions a standalone arm64 Python 3.12 `.venv`.
#   2. Installs all Python dependencies into `.venv` with automatic network retries.
#   3. Self-heals `libomp.dylib` inside `.venv` so LightGBM works without Homebrew `libomp`.
#   4. Auto-downloads all 4 datasets (~1.7 GB total) from verified zero-login public HTTPS mirrors
#      with byte-level HTTP Range resume & multi-mirror failover.
#   5. Runs the full 4-dataset benchmark under `caffeinate -dimsu` with checkpoint auto-resume.
# =====================================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

mkdir -p logs results reports data .bin

# -------------------------------------------------------------------------------------
# 1. Bootstrap Python 3.10-3.12 virtual environment (.venv) even on a bare Mac
# -------------------------------------------------------------------------------------
find_good_python() {
  for cand in python3.12 python3.11 python3.10 \
              /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3 \
              /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
              /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 \
              /usr/local/bin/python3 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)' >/dev/null 2>&1; then
        command -v "$cand"
        return 0
      fi
    fi
  done
  return 1
}

if [[ ! -x ".venv/bin/python" ]]; then
  echo "[setup] Provisioning isolated Python virtual environment in .venv..."
  if GOOD_PY="$(find_good_python)"; then
    echo "[setup] Using system Python: $GOOD_PY ($("$GOOD_PY" --version))"
    "$GOOD_PY" -m venv .venv
  else
    echo "[setup] No Python 3.10-3.12 found on machine; fetching standalone uv into $ROOT/.bin (no sudo/Homebrew needed)..."
    export UV_UNMANAGED_INSTALL="$ROOT/.bin"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    "$ROOT/.bin/uv" venv --python 3.12 --seed .venv
  fi
fi

# shellcheck disable=SC1091
source .venv/bin/activate

# -------------------------------------------------------------------------------------
# 2. Install Python dependencies (with automatic retries on transient network drops)
# -------------------------------------------------------------------------------------
echo "[setup] Installing & verifying Python packages in .venv..."
for attempt in 1 2 3; do
  if python -m pip install --upgrade -q pip && python -m pip install -q -r requirements.txt; then
    break
  fi
  if [[ "$attempt" -eq 3 ]]; then
    echo "[error] Failed to install Python dependencies after 3 attempts."
    exit 1
  fi
  echo "[setup] pip install transient error; retrying in 5s (attempt $((attempt+1))/3)..."
  sleep 5
done

# Self-heal macOS libomp for LightGBM on bare Macs without Homebrew & verify all imports
python scripts/bootstrap_macos_deps.py

# -------------------------------------------------------------------------------------
# 3. Auto-download all 4 datasets (zero login required; resumable HTTPS + fallbacks)
# -------------------------------------------------------------------------------------
if [[ "$*" != *"--data-dir"* ]]; then
  echo "[data] Ensuring all 4 benchmark datasets are downloaded in $ROOT/data (zero login required)..."
  python scripts/download_kaggle_data.py
fi

# -------------------------------------------------------------------------------------
# 4. Launch crash-proof overnight orchestrator under macOS sleep prevention
# -------------------------------------------------------------------------------------
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1

LOG_PATH="$ROOT/logs/overnight_$(date +%Y%m%d_%H%M%S).log"
echo "[run] Launching unattended 4-dataset benchmark (logging to $LOG_PATH)..."

if command -v caffeinate >/dev/null 2>&1; then
  echo "[run] macOS sleep prevention active via caffeinate -dimsu."
  caffeinate -dimsu python run_all.py --mode full "$@" 2>&1 | tee -a "$LOG_PATH"
else
  python run_all.py --mode full "$@" 2>&1 | tee -a "$LOG_PATH"
fi
