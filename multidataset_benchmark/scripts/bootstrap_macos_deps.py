#!/usr/bin/env python3
"""Self-heals macOS runtime dependencies inside `.venv` on a completely bare Mac (zero Homebrew / zero sudo).

Specifically:
  - `lightgbm` wheels on macOS link against `@rpath/libomp.dylib` pointing to `/opt/homebrew/opt/libomp/lib`.
    On a clean Mac without Homebrew `libomp`, `import lightgbm` fails with `Library not loaded: @rpath/libomp.dylib`.
  - `scikit-learn` wheels ALWAYS ship an Apple-signed `libomp.dylib` inside `sklearn/.dylibs/libomp.dylib`.
  - This script detects if `import lightgbm` fails (or lacks a resolvable `libomp.dylib`), copies `sklearn`'s
    `libomp.dylib` alongside `lib_lightgbm.dylib`, adds `@loader_path` to its Mach-O rpath via `install_name_tool`,
    re-signs ad-hoc via `codesign --force --sign -` (required on Apple Silicon arm64), and verifies all imports.
"""

from __future__ import annotations

import importlib
import pathlib
import platform
import shutil
import subprocess
import sys


def _repair_macos_lightgbm_libomp() -> None:
    if platform.system() != "Darwin":
        return
    try:
        import lightgbm  # noqa: F401
        return
    except OSError as err:
        print(f"[bootstrap] LightGBM native load needs libomp ({err}); self-healing from scikit-learn wheel...", flush=True)

    import sklearn

    site_dirs = [pathlib.Path(p) for p in sys.path if "site-packages" in p and pathlib.Path(p).exists()]
    lgb_dylib = None
    for sd in site_dirs:
        found = list((sd / "lightgbm").rglob("lib_lightgbm.dylib")) + list((sd / "lightgbm").rglob("lib_lightgbm.so"))
        if found:
            lgb_dylib = found[0]
            break
    if lgb_dylib is None:
        raise RuntimeError("Could not locate lib_lightgbm.dylib inside site-packages")

    sk_omp = next(pathlib.Path(sklearn.__file__).parent.rglob("libomp.dylib"), None)
    if sk_omp is None:
        raise RuntimeError("Could not locate bundled libomp.dylib inside scikit-learn")

    dst_omp = lgb_dylib.parent / "libomp.dylib"
    if not dst_omp.exists():
        shutil.copy2(sk_omp, dst_omp)

    # Add @loader_path rpath (ignore error if already present) and ad-hoc sign for Apple Silicon arm64
    subprocess.run(["install_name_tool", "-add_rpath", "@loader_path", str(lgb_dylib)], check=False)
    subprocess.run(["codesign", "--force", "--sign", "-", str(lgb_dylib)], check=True)
    subprocess.run(["codesign", "--force", "--sign", "-", str(dst_omp)], check=False)

    import lightgbm as lgb_check
    print(f"[bootstrap] LightGBM {lgb_check.__version__} self-healed and verified!", flush=True)


def verify_all_packages() -> None:
    _repair_macos_lightgbm_libomp()
    required = [
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "imblearn",
        "lightgbm",
        "torch",
        "ctgan",
        "pyarrow",
        "matplotlib",
        "PIL",
        "reportlab",
    ]
    versions = {}
    for mod in required:
        m = importlib.import_module(mod)
        versions[mod] = getattr(m, "__version__", "ok")
    import torch
    mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    print(f"[bootstrap] Verified all Python dependencies | Apple MPS={mps} | {versions}", flush=True)


if __name__ == "__main__":
    verify_all_packages()
