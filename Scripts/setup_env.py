"""CLI to verify disk/GPU environment and install or build the 4 custom CUDA kernels."""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from LiveST.Utils.config import load_config
from LiveST.Utils.env import check_disk_budget, get_env_key, get_gpu_info
from LiveST.Utils.hf_sync import HFStorageManager, compute_sha256

# Mandatory build/install order matching cross-package dependencies.
KERNEL_SPECS: tuple[tuple[str, str], ...] = (
    ("Third_party/Varlen-Gated-DeltaNet", "deltanet_v2"),
    ("Third_party/Vision-Gated-DeltaNet", "vision_deltanet"),
    ("Third_party/Varlen-Convolution", "varlen_convolution"),
    ("Third_party/Varlen-Attention", "varlen_transformer"),
)


def _get_git_sha(repo_dir: Path) -> str:
    """Return HEAD commit SHA for a git submodule directory."""
    if not repo_dir.exists():
        return "missing"
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _verify_kernel_imports() -> dict[str, bool]:
    """Verify each kernel package and its compiled `_C` extension can be imported."""
    results: dict[str, bool] = {}
    for _, pkg_name in KERNEL_SPECS:
        try:
            importlib.import_module(pkg_name)
            importlib.import_module(f"{pkg_name}._C")
            results[pkg_name] = True
        except Exception:
            results[pkg_name] = False
    return results


def _build_and_install_wheels(repo_root: Path, wheel_dir: Path) -> dict[str, Any]:
    """Build wheels for all 4 submodules in order and install them locally."""
    wheel_dir.mkdir(parents=True, exist_ok=True)
    built_wheels: dict[str, dict[str, str]] = {}

    for rel_path, pkg_name in KERNEL_SPECS:
        sub_dir = repo_root / rel_path
        if not sub_dir.is_dir():
            raise FileNotFoundError(f"Kernel submodule directory not found: {sub_dir}")

        existing_before = set(p.name for p in wheel_dir.glob("*.whl"))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "--ignore-requires-python",
                "-w",
                str(wheel_dir),
                str(sub_dir),
            ],
            check=True,
        )
        existing_after = set(p.name for p in wheel_dir.glob("*.whl"))
        new_wheels = sorted(existing_after - existing_before)
        if not new_wheels:
            raise RuntimeError(f"No wheel produced for {rel_path} ({pkg_name}).")

        for whl_name in new_wheels:
            whl_path = wheel_dir / whl_name
            built_wheels[whl_name] = {
                "package": pkg_name,
                "sha256": compute_sha256(whl_path),
            }
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--no-deps",
                    "--ignore-requires-python",
                    "--force-reinstall",
                    str(whl_path),
                ],
                check=True,
            )

    return built_wheels


def _install_wheels_from_dir(wheel_dir: Path, manifest: dict[str, Any]) -> None:
    """Install cached wheels offline from `wheel_dir` using manifest order."""
    wheel_names = list(manifest.get("wheels", {}).keys())
    if not wheel_names:
        raise ValueError("Wheel manifest contains no wheel entries.")

    ordered = sorted(
        wheel_names,
        key=lambda name: next(
            (i for i, (_, pkg) in enumerate(KERNEL_SPECS) if pkg.replace("_", "-") in name or pkg in name),
            len(KERNEL_SPECS),
        ),
    )
    for whl_name in ordered:
        whl_path = wheel_dir / whl_name
        if not whl_path.is_file():
            raise FileNotFoundError(f"Cached wheel missing: {whl_path}")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-index",
                "--no-deps",
                "--ignore-requires-python",
                "--force-reinstall",
                str(whl_path),
            ],
            check=True,
        )


def _manifest_matches_repo(manifest: dict[str, Any], repo_root: Path) -> bool:
    """Check whether cached wheel manifest matches current submodule git SHAs."""
    cached_shas = manifest.get("kernel_shas", {})
    for rel_path, pkg_name in KERNEL_SPECS:
        expected = _get_git_sha(repo_root / rel_path)
        if cached_shas.get(pkg_name) != expected:
            return False
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify LiveST environment and manage CUDA wheels.")
    parser.add_argument("--config", type=str, default="Configs/base_track_a.yaml")
    parser.add_argument("--wheel-dir", type=str, default=None, help="Directory to cache built/downloaded wheels.")
    parser.add_argument("--skip-build", action="store_true", help="Only inspect disk, GPU, and kernel imports.")
    parser.add_argument("--force-rebuild", action="store_true", help="Rebuild wheels even if HF cache matches.")
    parser.add_argument("--no-upload", action="store_true", help="Do not upload newly built wheels to HF Hub.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    repo_root = Path(__file__).resolve().parent.parent

    # 1. Inspect GPU, environment key, and disk budget.
    gpu_info = get_gpu_info()
    env_key = get_env_key()
    disk_report = check_disk_budget(
        paths=(cfg.data.working_dir, cfg.data.temp_dir, "/kaggle/input"),
        max_working_gb=cfg.data.max_working_gb,
        working_path=cfg.data.working_dir,
        strict=False,
    )

    print(f"[setup_env] env_key={env_key}")
    print(f"[setup_env] gpu={json.dumps(gpu_info)}")
    if disk_report["df_h"]:
        print(f"[setup_env] df -h:\n{disk_report['df_h']}")
    for warn in disk_report["warnings"]:
        print(f"[setup_env] WARNING: {warn}", file=sys.stderr)

    if args.skip_build:
        imports = _verify_kernel_imports()
        print(f"[setup_env] kernel_imports={json.dumps(imports)}")
        return 0

    if not gpu_info["cuda_available"]:
        print("[setup_env] No CUDA GPU detected; skipping CUDA kernel wheel build.")
        return 0

    if disk_report["over_budget"]:
        print("[setup_env] Aborting build because working directory exceeds disk budget.", file=sys.stderr)
        return 1

    wheel_dir = Path(args.wheel_dir) if args.wheel_dir else Path(cfg.data.temp_dir) / "wheels" / env_key
    hf = HFStorageManager(cfg.hf)
    used_cache = False

    # 2. Try reusing matching wheels from HuggingFace Hub.
    if hf.enabled and not args.force_rebuild:
        try:
            manifest = hf.download_wheels(env_key, wheel_dir)
            if manifest and _manifest_matches_repo(manifest, repo_root):
                print(f"[setup_env] Reusing cached wheels from HF for {env_key}.")
                _install_wheels_from_dir(wheel_dir, manifest)
                used_cache = True
            elif manifest:
                print("[setup_env] Cached wheel SHAs do not match current submodules; rebuilding.")
        except Exception as exc:
            print(f"[setup_env] Could not reuse HF wheels ({exc}); building from source.")

    # 3. Build from source in mandatory order if cache was not used.
    built_wheels: dict[str, Any] = {}
    if not used_cache:
        print("[setup_env] Building 4 CUDA kernel submodules...")
        built_wheels = _build_and_install_wheels(repo_root, wheel_dir)

    # 4. Verify compiled `_C` extensions.
    imports = _verify_kernel_imports()
    print(f"[setup_env] kernel_imports={json.dumps(imports)}")
    failed = [pkg for pkg, ok in imports.items() if not ok]
    if failed:
        raise RuntimeError(f"Failed to import compiled kernel extensions (_C): {failed}")

    # 5. Upload newly built wheels and manifest to HF Hub.
    if not used_cache and hf.enabled and hf.has_token and not args.no_upload:
        manifest = {
            "env_key": env_key,
            "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "torch": gpu_info["torch_version"],
            "cuda": gpu_info["cuda_version"],
            "sm_arch": gpu_info["sm_arch"],
            "kernel_shas": {pkg: _get_git_sha(repo_root / rel) for rel, pkg in KERNEL_SPECS},
            "wheels": built_wheels,
        }
        hf.upload_wheels(env_key, wheel_dir, manifest)
        print(f"[setup_env] Uploaded wheels and manifest to {cfg.hf.repo_id}/wheels/{env_key}/")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
