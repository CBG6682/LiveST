"""CLI and helper to package a manifest and sync run artifacts/logs to HuggingFace Hub."""

from __future__ import annotations

import argparse
import copy
import fnmatch
import json
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from LiveST.Utils.config import ExperimentConfig, load_config
from LiveST.Utils.hf_sync import HFStorageManager

EXCLUDED_PATTERNS: tuple[str, ...] = (
    "*.pt",
    "*.pth",
    "*.safetensors",
    "*.parquet",
    "*.whl",
    "*.pyc",
    "__pycache__/*",
    "*/__pycache__/*",
)


def _parse_overrides(pairs: list[str] | None) -> dict[str, Any]:
    """Parse CLI `--set section.key=val` arguments into a nested dict."""
    overrides: dict[str, Any] = {}
    if not pairs:
        return overrides
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Expected key=value override, got {item!r}.")
        dotted_key, raw_val = item.split("=", 1)
        val = yaml.safe_load(raw_val)
        parts = dotted_key.strip().split(".")
        cursor = overrides
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = val
    return overrides


def _get_git_commit() -> str | None:
    """Return the current HEAD git commit hash if available."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _is_excluded(rel_path: Path) -> bool:
    """Return True if a file path matches heavy/cache artifact exclusions."""
    if "__pycache__" in rel_path.parts:
        return True
    rel_posix = rel_path.as_posix()
    name = rel_path.name
    for pattern in EXCLUDED_PATTERNS:
        if fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(rel_posix, pattern):
            return True
    return False


def _resolve_dir_name(inc_path: Path, run_name: str) -> str:
    """Resolve a collision-free relative folder name under `runs/<run_name>/`."""
    if inc_path.name == run_name and inc_path.parent.name not in ("", ".", "/"):
        return f"{inc_path.parent.name}/{inc_path.name}"
    return inc_path.name


def sync_run_artifacts(
    cfg: ExperimentConfig,
    run_name: str,
    include_dirs: Sequence[str | Path],
    hf_prefix: str | None = None,
    manifest_out: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Scan artifact/log directories, write a manifest JSON, and optionally upload to HF Hub."""
    hf_cfg = copy.deepcopy(cfg.hf)
    if hf_prefix is not None:
        hf_cfg.prefix = hf_prefix.strip("/")

    remote_base = f"runs/{run_name}"
    full_remote_base = f"{hf_cfg.prefix}/{remote_base}" if hf_cfg.prefix else remote_base

    existing_dirs: list[tuple[Path, str]] = []
    manifest_files: list[dict[str, Any]] = []
    total_bytes = 0

    for raw_dir in include_dirs:
        inc_path = Path(raw_dir)
        if not inc_path.is_dir():
            print(f"[warn] Include directory not found, skipping: {inc_path}")
            continue
        dir_name = _resolve_dir_name(inc_path, run_name)
        existing_dirs.append((inc_path, dir_name))

        for item in sorted(inc_path.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(inc_path)
            if _is_excluded(rel):
                continue
            size = item.stat().st_size
            total_bytes += size
            manifest_files.append(
                {
                    "dir": dir_name,
                    "path": rel.as_posix(),
                    "remote_path": f"{full_remote_base}/{dir_name}/{rel.as_posix()}",
                    "bytes": size,
                }
            )

    manifest: dict[str, Any] = {
        "run_name": run_name,
        "repo_id": hf_cfg.repo_id,
        "remote_base": remote_base,
        "full_remote_base": full_remote_base,
        "git_commit": _get_git_commit(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "excluded_patterns": list(EXCLUDED_PATTERNS),
        "file_count": len(manifest_files),
        "total_bytes": total_bytes,
        "files": manifest_files,
    }

    # Write manifest JSON locally when requested or when an include directory exists.
    manifest_path: Path | None = None
    if manifest_out is not None:
        manifest_path = Path(manifest_out)
    elif existing_dirs:
        manifest_path = existing_dirs[0][0] / "run_artifacts_manifest.json"

    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[manifest] Wrote {manifest_path} ({len(manifest_files)} files, {total_bytes} bytes)")

    download_cmd = f'hf download {hf_cfg.repo_id} --include "{full_remote_base}/**" --local-dir .'

    result: dict[str, Any] = {
        "run_name": run_name,
        "repo_id": hf_cfg.repo_id,
        "remote_base": remote_base,
        "full_remote_base": full_remote_base,
        "manifest_path": str(manifest_path) if manifest_path is not None else None,
        "file_count": len(manifest_files),
        "total_bytes": total_bytes,
        "uploaded_dirs": [],
        "skipped_reason": None,
        "download_cmd": download_cmd,
    }

    if dry_run:
        result["skipped_reason"] = "dry_run"
        print(f"[dry-run] Skipping HF upload to {hf_cfg.repo_id}/{full_remote_base}")
        print(f"[download] {download_cmd}")
        return result

    if not hf_cfg.enabled:
        result["skipped_reason"] = "hf_disabled"
        print("[warn] HuggingFace sync is disabled in config; skipping upload.")
        print(f"[download] {download_cmd}")
        return result

    hf = HFStorageManager(hf_cfg)
    if not hf.has_token:
        result["skipped_reason"] = "missing_token"
        print(
            f"[warn] Environment variable '{hf_cfg.token_secret_name}' is not set; "
            "skipping HF artifact upload."
        )
        print(f"[download] {download_cmd}")
        return result

    # Upload each existing directory, ignoring heavy/cache files.
    uploaded_dirs: list[str] = []
    errors: list[str] = []
    for inc_path, dir_name in existing_dirs:
        remote_rel_dir = f"{remote_base}/{dir_name}"
        try:
            hf.upload_folder(
                local_dir=inc_path,
                remote_rel_dir=remote_rel_dir,
                commit_message=f"artifacts: sync {run_name}/{dir_name}",
                ignore_patterns=list(EXCLUDED_PATTERNS),
            )
            uploaded_dirs.append(remote_rel_dir)
            print(f"[hf] Uploaded {inc_path} -> {hf_cfg.repo_id}/{full_remote_base}/{dir_name}")
        except Exception as exc:
            err_msg = f"{inc_path} -> {remote_rel_dir}: {exc}"
            errors.append(err_msg)
            print(f"[warn] Failed to upload artifacts ({err_msg})")

    result["uploaded_dirs"] = uploaded_dirs
    if errors:
        result["errors"] = errors
    elif uploaded_dirs:
        done_remote_rel = f"{remote_base}/DONE.json"
        done_payload: dict[str, Any] = {
            "run": run_name,
            "time": datetime.now(timezone.utc).isoformat(),
            "commit": manifest["git_commit"],
            "file_count": len(manifest_files),
            "total_bytes": total_bytes,
            "repo_id": hf_cfg.repo_id,
            "remote_base": full_remote_base,
        }
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                done_path = Path(tmpdir) / "DONE.json"
                done_path.write_text(json.dumps(done_payload, indent=2), encoding="utf-8")
                hf.upload_file(
                    local_path=done_path,
                    remote_rel_path=done_remote_rel,
                    commit_message=f"artifacts: mark {run_name} done",
                )
            result["done_remote_path"] = f"{full_remote_base}/DONE.json"
            print(f"[hf] Uploaded {hf_cfg.repo_id}/{full_remote_base}/DONE.json")
        except Exception as exc:
            err_msg = f"DONE.json -> {done_remote_rel}: {exc}"
            errors.append(err_msg)
            result["errors"] = errors
            print(f"[warn] Failed to upload DONE.json ({err_msg})")
    print(f"[download] {download_cmd}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Package manifest and sync run Assets/Logs to HuggingFace Hub."
    )
    parser.add_argument("--config", type=str, required=True, help="Base YAML config path.")
    parser.add_argument("--overlay", type=str, action="append", default=None, help="Overlay YAML path(s).")
    parser.add_argument(
        "--set",
        dest="overrides",
        type=str,
        action="append",
        default=None,
        help="Nested key=val override.",
    )
    parser.add_argument("--run-name", type=str, default=None, help="Run name (default: cfg.train.run_name).")
    parser.add_argument(
        "--hf-prefix",
        type=str,
        default=None,
        help="Optional override for cfg.hf.prefix (e.g., 'smoke').",
    )
    parser.add_argument(
        "--include-dir",
        dest="include_dirs",
        type=str,
        action="append",
        default=None,
        help="Directory to scan and sync (repeatable; defaults to Assets and Logs).",
    )
    parser.add_argument(
        "--manifest-out",
        type=str,
        default=None,
        help="Optional output path for run_artifacts_manifest.json.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Write manifest without uploading to HF.")
    args = parser.parse_args()

    overrides = _parse_overrides(args.overrides)
    cfg = load_config(args.config, overlay_paths=args.overlay, overrides=overrides)
    run_name = args.run_name or cfg.train.run_name
    include_dirs = args.include_dirs if args.include_dirs else ["Assets", "Logs"]

    sync_run_artifacts(
        cfg=cfg,
        run_name=run_name,
        include_dirs=include_dirs,
        hf_prefix=args.hf_prefix,
        manifest_out=args.manifest_out,
        dry_run=bool(args.dry_run),
    )


if __name__ == "__main__":
    main()
