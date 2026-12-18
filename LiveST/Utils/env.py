"""Environment inspection, disk budget monitoring, and reproducibility utilities."""

from __future__ import annotations

import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

try:
    import numpy as np
except ImportError:  # pragma: no cover - allows running light env checks without numpy
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover - allows running light env checks without torch
    torch = None  # type: ignore[assignment]


_BYTES_PER_GB = 1024.0**3
_BYTES_PER_MB = 1024.0**2


def _dir_size_bytes(path: Path) -> int:
    """Compute total regular file size under `path` without following symlinks."""
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size

    total = 0
    for root, _, files in os.walk(path, followlinks=False):
        for fname in files:
            fpath = Path(root) / fname
            try:
                if not fpath.is_symlink():
                    total += fpath.stat().st_size
            except OSError:
                continue
    return total


def _run_df_h(paths: Sequence[str]) -> str:
    """Run `df -h` on existing paths and return formatted stdout."""
    existing = [str(p) for p in paths if Path(p).exists()]
    if not existing:
        return ""
    try:
        proc = subprocess.run(
            ["df", "-h", *existing],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def check_disk_budget(
    paths: Sequence[str] = ("/kaggle/working", "/kaggle/temp", "/kaggle/input"),
    max_working_gb: float = 16.0,
    working_path: str | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Inspect disk usage for target directories and enforce the working-dir budget.

    Parameters
    ----------
    paths:
        Directories to inspect via `shutil.disk_usage` and `df -h`.
    max_working_gb:
        Hard ceiling in GiB for the working directory used size.
    working_path:
        Optional explicit working directory path to check against `max_working_gb`.
        Defaults to the first path containing `"working"`, or `paths[0]` if non-empty.
    strict:
        If True, raise `RuntimeError` when the working directory exceeds `max_working_gb`.

    Returns
    -------
    dict[str, Any]
        Per-path usage stats, `df_h` text output, `over_budget` flag, and warnings.
    """
    report: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []

    target_working = working_path
    if target_working is None:
        for p in paths:
            if "working" in p:
                target_working = p
                break
        if target_working is None and paths:
            target_working = paths[0]

    working_used_gb = 0.0
    over_budget = False

    for raw_path in paths:
        p = Path(raw_path)
        if not p.exists():
            report[raw_path] = {"exists": False}
            continue

        usage = shutil.disk_usage(p)
        dir_used_gb = _dir_size_bytes(p) / _BYTES_PER_GB if raw_path == target_working else None
        entry: dict[str, Any] = {
            "exists": True,
            "fs_total_gb": round(usage.total / _BYTES_PER_GB, 3),
            "fs_used_gb": round(usage.used / _BYTES_PER_GB, 3),
            "fs_free_gb": round(usage.free / _BYTES_PER_GB, 3),
        }
        if dir_used_gb is not None:
            entry["dir_used_gb"] = round(dir_used_gb, 3)
            working_used_gb = dir_used_gb
        report[raw_path] = entry

    if target_working and report.get(target_working, {}).get("exists"):
        if working_used_gb > max_working_gb:
            over_budget = True
            msg = (
                f"Working directory '{target_working}' uses {working_used_gb:.2f} GiB, "
                f"exceeding budget of {max_working_gb:.2f} GiB."
            )
            warnings.append(msg)
            if strict:
                raise RuntimeError(msg)

    return {
        "paths": report,
        "working_path": target_working,
        "working_used_gb": round(working_used_gb, 3),
        "max_working_gb": max_working_gb,
        "over_budget": over_budget,
        "warnings": warnings,
        "df_h": _run_df_h(paths),
    }


def get_gpu_info() -> dict[str, Any]:
    """Return CUDA device metadata, safely handling CPU-only environments."""
    if torch is None or not torch.cuda.is_available():
        return {
            "cuda_available": False,
            "device_count": 0,
            "name": "cpu",
            "compute_capability": None,
            "sm_arch": "cpu",
            "total_vram_mb": 0.0,
            "cuda_version": None,
            "torch_version": torch.__version__ if torch is not None else "unavailable",
        }

    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    major, minor = torch.cuda.get_device_capability(idx)
    return {
        "cuda_available": True,
        "device_count": torch.cuda.device_count(),
        "current_device": idx,
        "name": props.name,
        "compute_capability": f"{major}.{minor}",
        "sm_arch": f"sm_{major}{minor}",
        "total_vram_mb": round(props.total_memory / _BYTES_PER_MB, 1),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
    }


def get_env_key() -> str:
    """Build a canonical wheel cache key such as `py310_torch24_cu121_sm75`."""
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"

    if torch is None:
        return f"{py_tag}_notorch_cpu"

    torch_match = re.match(r"(\d+)\.(\d+)", torch.__version__)
    torch_tag = f"torch{torch_match.group(1)}{torch_match.group(2)}" if torch_match else "torchunk"

    cuda_ver = torch.version.cuda
    if cuda_ver:
        cuda_digits = cuda_ver.replace(".", "")
        cuda_tag = f"cu{cuda_digits}"
    else:
        cuda_tag = "cpu"

    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        arch_tag = f"sm{major}{minor}"
    else:
        arch_tag = "cpu"

    return f"{py_tag}_{torch_tag}_{cuda_tag}_{arch_tag}"


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
