"""HuggingFace Hub storage manager for wheels, datasets, checkpoints, and results."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from LiveST.Utils.config import HFConfig

_T = TypeVar("_T")
_NON_RETRYABLE_ERRORS = (FileNotFoundError, NotADirectoryError, ValueError, RuntimeError)


def compute_sha256(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a local file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found for sha256 check: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class HFStorageManager:
    """Manage artifacts inside a single HuggingFace repository (`CBG6682/LiveST`).

    Supports an optional path `prefix` (e.g., `"smoke"` for isolated smoke tests).
    Tokens are read strictly from environment variables and never logged.
    """

    def __init__(self, cfg: HFConfig, token: str | None = None) -> None:
        self.cfg = cfg
        self.repo_id = cfg.repo_id
        self.repo_type = cfg.repo_type
        self.prefix = cfg.prefix.strip("/")
        self.enabled = cfg.enabled
        self._token = token if token is not None else os.environ.get(cfg.token_secret_name)
        self._api = HfApi(token=self._token) if self.enabled else None

    @property
    def has_token(self) -> bool:
        """Return whether a HuggingFace token is available without exposing it."""
        return bool(self._token)

    def _remote_path(self, rel_path: str) -> str:
        clean = rel_path.strip("/")
        if not self.prefix:
            return clean
        return f"{self.prefix}/{clean}" if clean else self.prefix

    def _require_api(self) -> HfApi:
        if not self.enabled or self._api is None:
            raise RuntimeError("HFStorageManager is disabled via configuration.")
        return self._api

    def _retry_call(
        self,
        fn: Callable[[], _T],
        op_name: str,
        max_retries: int = 3,
        base_delay: float = 5.0,
    ) -> _T:
        """Execute a Hub call with exponential backoff on transient failures."""
        for attempt in range(max_retries + 1):
            try:
                return fn()
            except _NON_RETRYABLE_ERRORS:
                raise
            except Exception as exc:
                if attempt >= max_retries:
                    raise
                delay = base_delay * (2 ** attempt)
                print(
                    f"[warn] HF {op_name} failed (attempt {attempt + 1}/{max_retries + 1}): "
                    f"{exc}; retrying in {delay:.1f}s"
                )
                time.sleep(delay)
        raise RuntimeError(f"Unreachable retry state for HF {op_name}")

    def ensure_repo(self) -> None:
        """Create the target HuggingFace repository if it does not yet exist."""
        api = self._require_api()
        self._retry_call(
            lambda: api.create_repo(
                repo_id=self.repo_id,
                repo_type=self.repo_type,
                exist_ok=True,
            ),
            op_name="ensure_repo",
        )

    def list_files(self, subdir: str = "") -> list[str]:
        """List repository files under `subdir` (relative to configured prefix)."""
        api = self._require_api()
        remote_prefix = self._remote_path(subdir)
        all_files = self._retry_call(
            lambda: api.list_repo_files(repo_id=self.repo_id, repo_type=self.repo_type),
            op_name=f"list_files({remote_prefix or '/'})",
        )
        if not remote_prefix:
            return list(all_files)
        prefix_slash = f"{remote_prefix}/"
        return [f for f in all_files if f == remote_prefix or f.startswith(prefix_slash)]

    def file_exists(self, rel_path: str) -> bool:
        """Check whether a file exists under the configured prefix on the Hub."""
        if not self.enabled:
            return False
        remote = self._remote_path(rel_path)
        return remote in self.list_files(str(Path(rel_path).parent).replace(".", ""))

    # --- Generic File, Folder & JSON Operations ---

    def upload_file(
        self,
        local_path: str | Path,
        remote_rel_path: str,
        commit_message: str | None = None,
    ) -> str:
        """Upload a single file to the Hub and return its local SHA-256 digest."""
        api = self._require_api()
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"Cannot upload missing file: {src}")
        sha256 = compute_sha256(src)
        remote = self._remote_path(remote_rel_path)
        self._retry_call(
            lambda: api.upload_file(
                path_or_fileobj=str(src),
                path_in_repo=remote,
                repo_id=self.repo_id,
                repo_type=self.repo_type,
                commit_message=commit_message or f"upload: {remote}",
            ),
            op_name=f"upload_file({remote})",
        )
        return sha256

    def download_file(
        self,
        remote_rel_path: str,
        local_dest: str | Path,
        expected_sha256: str | None = None,
        force: bool = False,
    ) -> Path:
        """Download a single file from the Hub and optionally verify its SHA-256."""
        self._require_api()
        dest = Path(local_dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        remote = self._remote_path(remote_rel_path)

        cached = self._retry_call(
            lambda: hf_hub_download(
                repo_id=self.repo_id,
                repo_type=self.repo_type,
                filename=remote,
                token=self._token,
                force_download=force,
            ),
            op_name=f"download_file({remote})",
        )
        shutil.copy2(cached, dest)

        if expected_sha256 is not None:
            actual = compute_sha256(dest)
            if actual != expected_sha256:
                dest.unlink(missing_ok=True)
                raise ValueError(
                    f"SHA-256 mismatch for '{remote}': expected {expected_sha256}, got {actual}."
                )
        return dest

    def upload_folder(
        self,
        local_dir: str | Path,
        remote_rel_dir: str,
        commit_message: str | None = None,
        allow_patterns: list[str] | None = None,
        ignore_patterns: list[str] | None = None,
    ) -> None:
        """Upload a local directory to a subdirectory inside the Hub repository."""
        api = self._require_api()
        src = Path(local_dir)
        if not src.is_dir():
            raise NotADirectoryError(f"Cannot upload missing directory: {src}")
        remote = self._remote_path(remote_rel_dir)
        self._retry_call(
            lambda: api.upload_folder(
                folder_path=str(src),
                path_in_repo=remote,
                repo_id=self.repo_id,
                repo_type=self.repo_type,
                commit_message=commit_message or f"upload folder: {remote}",
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns,
            ),
            op_name=f"upload_folder({remote})",
        )

    def download_folder(
        self,
        remote_rel_dir: str,
        local_dir: str | Path,
        allow_patterns: list[str] | None = None,
    ) -> Path:
        """Download a Hub subdirectory into `local_dir`."""
        self._require_api()
        dest = Path(local_dir)
        dest.mkdir(parents=True, exist_ok=True)
        remote = self._remote_path(remote_rel_dir).strip("/")

        patterns = [f"{remote}/**"] if not allow_patterns else [f"{remote}/{p}" for p in allow_patterns]
        with tempfile.TemporaryDirectory() as tmp_dir:
            self._retry_call(
                lambda: snapshot_download(
                    repo_id=self.repo_id,
                    repo_type=self.repo_type,
                    token=self._token,
                    allow_patterns=patterns,
                    local_dir=tmp_dir,
                ),
                op_name=f"download_folder({remote})",
            )
            src_root = Path(tmp_dir) / remote
            if src_root.is_dir():
                for item in src_root.rglob("*"):
                    if item.is_file():
                        rel = item.relative_to(src_root)
                        target = dest / rel
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(item, target)
        return dest

    def upload_json(self, data: dict[str, Any], remote_rel_path: str) -> str:
        """Serialize a dict as JSON and upload it to the Hub."""
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            json.dump(data, tmp, indent=2)
            tmp_path = Path(tmp.name)
        try:
            return self.upload_file(tmp_path, remote_rel_path, commit_message=f"update: {remote_rel_path}")
        finally:
            tmp_path.unlink(missing_ok=True)

    def download_json(self, remote_rel_path: str) -> dict[str, Any] | None:
        """Download and parse a JSON file from the Hub, returning None if absent."""
        if not self.enabled:
            return None
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                local_path = self.download_file(remote_rel_path, Path(tmp_dir) / "manifest.json")
                with local_path.open("r", encoding="utf-8") as fh:
                    return json.load(fh)
        except Exception:
            return None

    # --- Domain Helpers (Wheels & Checkpoints) ---

    def upload_wheels(
        self,
        env_key: str,
        wheel_dir: str | Path,
        manifest: dict[str, Any],
    ) -> None:
        """Upload built wheels and their manifest for `env_key`."""
        src = Path(wheel_dir)
        remote_dir = f"wheels/{env_key}"
        self.upload_folder(
            src,
            remote_dir,
            commit_message=f"wheels: upload {env_key}",
            allow_patterns=["*.whl"],
        )
        self.upload_json(manifest, f"{remote_dir}/manifest.json")

    def download_wheels(
        self,
        env_key: str,
        dest_dir: str | Path,
    ) -> dict[str, Any] | None:
        """Download wheels for `env_key` and verify each wheel SHA-256 against manifest."""
        remote_dir = f"wheels/{env_key}"
        manifest = self.download_json(f"{remote_dir}/manifest.json")
        if not manifest:
            return None

        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        wheels = manifest.get("wheels", {})
        for filename, meta in wheels.items():
            expected_sha = meta.get("sha256") if isinstance(meta, dict) else meta
            self.download_file(
                f"{remote_dir}/{filename}",
                dest / filename,
                expected_sha256=expected_sha,
            )
        return manifest

    def delete_remote_prefix(self, remote_rel_dir: str, commit_message: str | None = None) -> int:
        """Delete all files under `remote_rel_dir` inside the repository."""
        api = self._require_api()
        files = self.list_files(remote_rel_dir)
        if not files:
            return 0
        for remote_file in files:
            api.delete_file(
                path_in_repo=remote_file,
                repo_id=self.repo_id,
                repo_type=self.repo_type,
                commit_message=commit_message or f"cleanup: {remote_rel_dir}",
            )
        return len(files)

    def clear_stage_step_checkpoints(self, stage_rel_dir: str) -> int:
        """Delete stale `step_*` checkpoint folders for a specific stage directory."""
        files = self.list_files(stage_rel_dir)
        stage_remote = self._remote_path(stage_rel_dir).strip("/")
        api = self._require_api()
        deleted = 0
        for remote_file in files:
            rel = remote_file[len(stage_remote) + 1 :] if remote_file.startswith(f"{stage_remote}/") else ""
            if rel.startswith("step_"):
                api.delete_file(
                    path_in_repo=remote_file,
                    repo_id=self.repo_id,
                    repo_type=self.repo_type,
                    commit_message=f"cleanup stale step ckpt: {remote_file}",
                )
                deleted += 1
        return deleted

    def upload_checkpoint(
        self,
        local_dir: str | Path,
        stage_rel_dir: str,
        slot: str = "last",
        resume: bool = True,
    ) -> None:
        """Upload a checkpoint folder (`last`, `best`, or `step_XXXXXX`) to HF.

        When `resume=False` and uploading a fresh run's checkpoint, stale `step_*`
        directories in the same stage are removed first.
        """
        if not resume and slot == "last":
            self.clear_stage_step_checkpoints(stage_rel_dir)
        remote_dir = f"{stage_rel_dir.strip('/')}/{slot.strip('/')}"
        self.upload_folder(
            local_dir,
            remote_dir,
            commit_message=f"ckpt: {remote_dir}",
        )

    def download_checkpoint(
        self,
        stage_rel_dir: str,
        local_dir: str | Path,
        resume: bool = True,
        prefer: str = "last",
        prev_stage_rel_dir: str | None = None,
    ) -> bool:
        """Download a checkpoint from HF according to resume semantics.

        When `resume=True`, tries `stage_rel_dir/prefer` (falling back to `best` if
        `prefer=="last"`), then `prev_stage_rel_dir/best` if provided.
        When `resume=False`, skips existing checkpoints for the current stage and
        returns False.
        """
        if not self.enabled or not resume:
            return False

        candidates = [f"{stage_rel_dir.strip('/')}/{prefer.strip('/')}"]
        if prefer != "best":
            candidates.append(f"{stage_rel_dir.strip('/')}/best")
        if prev_stage_rel_dir:
            candidates.append(f"{prev_stage_rel_dir.strip('/')}/best")

        for candidate in candidates:
            existing = self.list_files(candidate)
            if existing:
                self.download_folder(candidate, local_dir)
                return True
        return False
