"""Apple Silicon (M5 Pro 64 GB) hardware tuning, memory cleanup, and atomic checkpoint I/O."""

from __future__ import annotations

import gc
import json
import os
import platform
from pathlib import Path
from typing import Any

import pandas as pd


def detect_hardware(prefer_device: str = "auto") -> dict[str, Any]:
    """Detects Apple Silicon MPS / CUDA / CPU and sets safe thread budgets."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

    import torch

    cpu_count = os.cpu_count() or 4
    # Leave 2 cores free for macOS / thermal stability on overnight M5 Pro runs
    n_jobs = max(1, min(cpu_count - 2, 12)) if cpu_count > 4 else max(1, cpu_count - 1)
    # On macOS, PyTorch and scikit-learn/LightGBM ship separate libomp runtimes;
    # keeping torch CPU intra-op threads at 1 avoids macOS dual-libomp pthread_mutex_init SIGSEGV
    # while Apple Silicon MPS GPU handles neural/diffusion compute at full speed.
    torch_threads = 1 if platform.system() == "Darwin" else max(1, min(cpu_count - 2, 10))

    if prefer_device == "cpu":
        device = torch.device("cpu")
    elif prefer_device == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
    elif prefer_device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    elif prefer_device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device("cpu")

    torch.set_num_threads(torch_threads)
    return dict(
        device=device,
        device_str=str(device),
        cpu_count=cpu_count,
        n_jobs=n_jobs,
        torch_threads=torch_threads,
        machine=platform.machine(),
        platform=platform.platform(),
        python=platform.python_version(),
        torch=str(torch.__version__),
    )


def release_memory():
    """Reclaims Python + MPS/CUDA unified memory between stages/seeds."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def atomic_write_csv(df: pd.DataFrame, path: Path):
    """Writes CSV via temp file + atomic rename so a crash never corrupts checkpoints."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def atomic_write_json(obj: Any, path: Path):
    """Writes JSON via temp file + atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def mark_stage_done(stage_dir: Path, metadata: dict[str, Any] | None = None):
    atomic_write_json(dict(status="complete", **(metadata or {})), stage_dir / ".done.json")


def is_stage_done(stage_dir: Path) -> bool:
    p = stage_dir / ".done.json"
    if not p.exists():
        return False
    try:
        return json.loads(p.read_text()).get("status") == "complete"
    except Exception:
        return False
