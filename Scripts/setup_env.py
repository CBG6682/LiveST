"""CLI to verify disk/GPU environment and install or build the 4 custom CUDA kernels."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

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

# Relative nested CUTLASS locations inside each kernel submodule.
KERNEL_CUTLASS_LINKS: tuple[tuple[str, str], ...] = (
    ("Third_party/Varlen-Gated-DeltaNet", "third_party/cutlass"),
    ("Third_party/Vision-Gated-DeltaNet", "third_party/cutlass"),
    ("Third_party/Varlen-Convolution", "Third_party/cutlass"),
    ("Third_party/Varlen-Attention", "third_party/cutlass"),
)

# Non-torch runtime/build packages checked by `_ensure_project_packages`.
_NON_TORCH_PACKAGES: tuple[tuple[str, str], ...] = (
    ("lpips", "lpips"),
    ("ninja", "ninja"),
    ("einops", "einops"),
    ("safetensors", "safetensors"),
    ("huggingface_hub", "huggingface_hub"),
    ("yaml", "pyyaml"),
    ("pyarrow", "pyarrow"),
    ("skimage", "scikit-image"),
    ("cv2", "opencv-python-headless"),
    ("tqdm", "tqdm"),
)

_CUTLASS_REPO_URL = "https://github.com/NVIDIA/cutlass.git"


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


def ensure_shared_cutlass(repo_root: Path) -> Path:
    """Ensure a single shared CUTLASS checkout exists and symlink all kernel submodules to it."""
    shared_cutlass = (repo_root / "Third_party" / "cutlass").resolve()
    sentinel = shared_cutlass / "include" / "cute" / "tensor.hpp"

    if not sentinel.is_file():
        print("[setup_env] Initializing shared Third_party/cutlass submodule...")
        try:
            subprocess.run(
                ["git", "-C", str(repo_root), "submodule", "update", "--init", "--depth", "1", "Third_party/cutlass"],
                check=True,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"[setup_env] Submodule init failed ({exc}); falling back to shallow clone.")

    if not sentinel.is_file():
        if shared_cutlass.is_symlink():
            shared_cutlass.unlink()
        elif shared_cutlass.is_dir():
            shutil.rmtree(shared_cutlass)
        shared_cutlass.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", _CUTLASS_REPO_URL, str(shared_cutlass)],
            check=True,
        )

    if not sentinel.is_file():
        raise FileNotFoundError(f"CUTLASS header not found after setup: {sentinel}")

    os.environ["CUTLASS_PATH"] = str(shared_cutlass)

    for sub_rel, link_rel in KERNEL_CUTLASS_LINKS:
        sub_dir = repo_root / sub_rel
        if not sub_dir.is_dir():
            continue
        link_path = sub_dir / link_rel
        link_path.parent.mkdir(parents=True, exist_ok=True)

        if link_path.is_symlink():
            try:
                if link_path.resolve() == shared_cutlass and (link_path / "include" / "cute" / "tensor.hpp").is_file():
                    continue
            except OSError:
                pass
            link_path.unlink()
        elif link_path.exists():
            if link_path.is_dir():
                shutil.rmtree(link_path)
            else:
                link_path.unlink()

        link_path.symlink_to(shared_cutlass, target_is_directory=True)

    return shared_cutlass


def _ensure_project_packages(repo_root: Path) -> None:
    """Install LiveST editable package and any missing non-torch dependencies."""
    needs_editable = True
    try:
        dist = importlib.metadata.distribution("LiveST")
        if dist is not None:
            needs_editable = False
    except importlib.metadata.PackageNotFoundError:
        needs_editable = True

    if needs_editable:
        print("[setup_env] Installing LiveST in editable mode...")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--no-deps",
                "--no-build-isolation",
                "-e",
                str(repo_root),
            ],
            check=True,
        )

    missing: list[str] = []
    for import_name, pip_name in _NON_TORCH_PACKAGES:
        if importlib.util.find_spec(import_name) is None:
            missing.append(pip_name)

    if missing:
        print(f"[setup_env] Installing missing non-torch packages: {', '.join(missing)}")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *missing],
            check=True,
        )


def _verify_single_kernel_subprocess(pkg_name: str) -> tuple[bool, str]:
    """Verify a kernel package and its `_C` extension in a fresh Python subprocess."""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", f"import {pkg_name}, {pkg_name}._C"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)

    if proc.returncode == 0:
        return True, ""
    detail = (proc.stderr or proc.stdout).strip()
    return False, detail


def _verify_kernel_imports() -> dict[str, bool]:
    """Verify each kernel package and its compiled `_C` extension in clean subprocesses."""
    results: dict[str, bool] = {}
    for _, pkg_name in KERNEL_SPECS:
        ok, err = _verify_single_kernel_subprocess(pkg_name)
        results[pkg_name] = ok
        if not ok and err:
            print(f"[setup_env] Kernel import failed for {pkg_name}: {err}", file=sys.stderr)
    return results


def _build_and_install_single_wheel(
    sub_dir: Path,
    pkg_name: str,
    wheel_dir: Path,
    env: dict[str, str],
) -> tuple[list[str], dict[str, dict[str, str]]]:
    """Build and install wheel(s) for a single kernel submodule."""
    existing_before = {p.name for p in wheel_dir.glob("*.whl")}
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
        env=env,
    )
    existing_after = {p.name for p in wheel_dir.glob("*.whl")}
    new_wheels = sorted(existing_after - existing_before)
    if not new_wheels:
        raise RuntimeError(f"No wheel produced for {sub_dir} ({pkg_name}).")

    entries: dict[str, dict[str, str]] = {}
    for whl_name in new_wheels:
        whl_path = wheel_dir / whl_name
        entries[whl_name] = {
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
            env=env,
        )

    return new_wheels, entries


def _build_and_install_wheels(
    repo_root: Path,
    wheel_dir: Path,
    cutlass_dir: Path,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build wheels for all 4 submodules in order and install them locally with ABI retry."""
    wheel_dir.mkdir(parents=True, exist_ok=True)
    built_wheels: dict[str, dict[str, str]] = {}
    env = {**os.environ, "CUTLASS_PATH": str(cutlass_dir)}
    if force_rebuild:
        env["FORCE_REBUILD"] = "1"

    for rel_path, pkg_name in KERNEL_SPECS:
        sub_dir = repo_root / rel_path
        if not sub_dir.is_dir():
            raise FileNotFoundError(f"Kernel submodule directory not found: {sub_dir}")

        new_wheels, entries = _build_and_install_single_wheel(sub_dir, pkg_name, wheel_dir, env)
        ok, err = _verify_single_kernel_subprocess(pkg_name)

        if not ok and not force_rebuild:
            print(
                f"[setup_env] {pkg_name}._C failed subprocess verification ({err}); "
                "rebuilding with FORCE_REBUILD=1...",
                file=sys.stderr,
            )
            for whl_name in new_wheels:
                (wheel_dir / whl_name).unlink(missing_ok=True)
            retry_env = {**env, "FORCE_REBUILD": "1"}
            new_wheels, entries = _build_and_install_single_wheel(sub_dir, pkg_name, wheel_dir, retry_env)
            ok, err = _verify_single_kernel_subprocess(pkg_name)
            if not ok:
                raise RuntimeError(f"Failed to import {pkg_name}._C after FORCE_REBUILD=1: {err}")
        elif not ok:
            raise RuntimeError(f"Failed to import {pkg_name}._C after build: {err}")

        built_wheels.update(entries)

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


def _write_manifest(wheel_dir: Path, manifest: dict[str, Any]) -> Path:
    """Persist wheel manifest JSON inside `wheel_dir`."""
    wheel_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = wheel_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest_path


def _load_valid_local_manifest(wheel_dir: Path, repo_root: Path) -> dict[str, Any] | None:
    """Return local manifest if it exists, matches submodule SHAs, and all wheel SHA-256 digests verify."""
    manifest_path = wheel_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        with manifest_path.open("r", encoding="utf-8") as fh:
            manifest = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(manifest, dict) or not _manifest_matches_repo(manifest, repo_root):
        return None

    wheels = manifest.get("wheels")
    if not isinstance(wheels, dict) or not wheels:
        return None

    for whl_name, meta in wheels.items():
        whl_path = wheel_dir / whl_name
        if not whl_path.is_file():
            return None
        expected_sha = meta.get("sha256") if isinstance(meta, dict) else meta
        if not expected_sha or compute_sha256(whl_path) != expected_sha:
            return None

    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify LiveST environment and manage CUDA wheels.")
    parser.add_argument("--config", type=str, default="Configs/base_track_a.yaml")
    parser.add_argument("--wheel-dir", type=str, default=None, help="Directory to cache built/downloaded wheels.")
    parser.add_argument("--skip-build", action="store_true", help="Only inspect disk, GPU, and kernel imports.")
    parser.add_argument("--skip-pip-deps", action="store_true", help="Skip editable LiveST and non-torch pip installs.")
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

    if not args.skip_pip_deps:
        _ensure_project_packages(repo_root)

    if not gpu_info["cuda_available"]:
        print("[setup_env] No CUDA GPU detected; skipping CUDA kernel wheel build.")
        return 0

    if disk_report["over_budget"]:
        print("[setup_env] Aborting build because working directory exceeds disk budget.", file=sys.stderr)
        return 1

    if args.wheel_dir:
        wheel_dir = Path(args.wheel_dir)
    elif Path(cfg.data.working_dir).exists():
        wheel_dir = Path(cfg.data.working_dir) / "wheels" / env_key
    else:
        wheel_dir = Path(cfg.data.temp_dir) / "wheels" / env_key

    hf = HFStorageManager(cfg.hf)
    used_cache = False
    used_local_cache = False
    active_manifest: dict[str, Any] | None = None

    # 2a. Try reusing valid wheels from local cache first.
    if not args.force_rebuild:
        local_manifest = _load_valid_local_manifest(wheel_dir, repo_root)
        if local_manifest is not None:
            print(f"[setup_env] Reusing local cached wheels from {wheel_dir} for {env_key}.")
            _install_wheels_from_dir(wheel_dir, local_manifest)
            used_cache = True
            used_local_cache = True
            active_manifest = local_manifest

    # 2b. Try reusing matching wheels from HuggingFace Hub.
    if not used_cache and hf.enabled and not args.force_rebuild:
        try:
            manifest = hf.download_wheels(env_key, wheel_dir)
            if manifest and _manifest_matches_repo(manifest, repo_root):
                print(f"[setup_env] Reusing cached wheels from HF for {env_key}.")
                _write_manifest(wheel_dir, manifest)
                _install_wheels_from_dir(wheel_dir, manifest)
                used_cache = True
                active_manifest = manifest
            elif manifest:
                print("[setup_env] Cached wheel SHAs do not match current submodules; rebuilding.")
        except Exception as exc:
            print(f"[setup_env] Could not reuse HF wheels ({exc}); building from source.")

    # 3. Build from source in mandatory order if cache was not used.
    built_wheels: dict[str, Any] = {}
    if not used_cache:
        cutlass_dir = ensure_shared_cutlass(repo_root)
        print(f"[setup_env] Using shared CUTLASS at {cutlass_dir}")
        print("[setup_env] Building 4 CUDA kernel submodules...")
        built_wheels = _build_and_install_wheels(
            repo_root,
            wheel_dir,
            cutlass_dir=cutlass_dir,
            force_rebuild=args.force_rebuild,
        )
        active_manifest = {
            "env_key": env_key,
            "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "torch": gpu_info["torch_version"],
            "cuda": gpu_info["cuda_version"],
            "sm_arch": gpu_info["sm_arch"],
            "kernel_shas": {pkg: _get_git_sha(repo_root / rel) for rel, pkg in KERNEL_SPECS},
            "wheels": built_wheels,
        }
        _write_manifest(wheel_dir, active_manifest)
        print(f"[setup_env] Saved wheels and manifest locally at {wheel_dir}")

    # 4. Verify compiled `_C` extensions.
    imports = _verify_kernel_imports()
    print(f"[setup_env] kernel_imports={json.dumps(imports)}")
    failed = [pkg for pkg, ok in imports.items() if not ok]
    if failed:
        raise RuntimeError(f"Failed to import compiled kernel extensions (_C): {failed}")

    # 5. Upload newly built (or un-synced local) wheels and manifest to HF Hub.
    if hf.enabled and not args.no_upload:
        if hf.has_token:
            should_upload = not used_cache
            if used_local_cache:
                remote_manifest = hf.download_json(f"wheels/{env_key}/manifest.json")
                should_upload = not (
                    isinstance(remote_manifest, dict) and _manifest_matches_repo(remote_manifest, repo_root)
                )
            if should_upload and active_manifest is not None:
                hf.ensure_repo()
                hf.upload_wheels(env_key, wheel_dir, active_manifest)
                print(f"[setup_env] Uploaded wheels and manifest to {cfg.hf.repo_id}/wheels/{env_key}/")
        else:
            print(
                f"[setup_env] WARNING: HF_TOKEN not set; wheels saved locally at {wheel_dir} (skipped HF upload)."
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
