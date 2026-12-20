"""Streaming dataset preprocessing pipeline for LiveST with strict disk budgets."""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import shutil
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

from LiveST.Utils.hf_sync import compute_sha256

_BYTES_PER_GB = 1024.0**3
_VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

_TRIPLET_SCHEMA = pa.schema(
    [
        ("im1", pa.binary()),
        ("im2", pa.binary()),
        ("im3", pa.binary()),
        ("t", pa.float32()),
        ("sequence_id", pa.string()),
        ("clip_name", pa.string()),
    ]
)


# --- Codec, Disk Budget & Manifest Helpers ---


def encode_image_bytes(img_rgb: np.ndarray, codec: str = "jpeg95") -> bytes:
    """Encode an HxWx3 uint8 RGB numpy array using the configured HR codec."""
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {img_rgb.shape}.")
    pil_img = Image.fromarray(img_rgb, mode="RGB")
    buf = io.BytesIO()
    if codec == "webp_lossless":
        pil_img.save(buf, format="WEBP", lossless=True, quality=100, method=4)
    elif codec == "png":
        pil_img.save(buf, format="PNG", compress_level=6)
    elif codec == "jpeg95":
        pil_img.save(buf, format="JPEG", quality=95, subsampling=0)
    elif codec == "jpeg98":
        pil_img.save(buf, format="JPEG", quality=98, subsampling=0)
    else:
        raise ValueError(
            f"Unsupported hr_codec={codec!r}; expected 'webp_lossless', 'png', 'jpeg95', or 'jpeg98'."
        )
    return buf.getvalue()


def _extract_hf_image_rgb(value: Any) -> np.ndarray:
    """Decode a HuggingFace Image cell (struct dict, bytes, or PIL Image) to RGB uint8."""
    if isinstance(value, dict):
        raw_bytes = value.get("bytes")
        raw_path = value.get("path")
        if raw_bytes is not None:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                return np.asarray(img.convert("RGB"), dtype=np.uint8)
        if raw_path and Path(raw_path).is_file():
            with Image.open(raw_path) as img:
                return np.asarray(img.convert("RGB"), dtype=np.uint8)
        raise ValueError(f"Unsupported HF image struct keys: {list(value.keys())}")
    if isinstance(value, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(value))) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    if isinstance(value, Image.Image):
        return np.asarray(value.convert("RGB"), dtype=np.uint8)
    raise TypeError(f"Cannot decode image cell of type {type(value).__name__}.")


def _dir_size_gb(path: Path) -> float:
    """Return total regular file size under `path` in GiB."""
    if not path.exists():
        return 0.0
    total = 0
    for root, _, files in os.walk(path, followlinks=False):
        for fname in files:
            fpath = Path(root) / fname
            try:
                if not fpath.is_symlink():
                    total += fpath.stat().st_size
            except OSError:
                continue
    return total / _BYTES_PER_GB


def _enforce_budget(out_dir: Path, budget_gb: float, label: str) -> float:
    """Raise RuntimeError with clear size reporting if `out_dir` exceeds `budget_gb`."""
    used_gb = _dir_size_gb(out_dir)
    if used_gb > budget_gb:
        raise RuntimeError(
            f"Preprocessing budget exceeded for {label}: "
            f"used {used_gb:.2f} GiB > budget {budget_gb:.2f} GiB in '{out_dir}'."
        )
    return used_gb


def _write_triplet_shard(records: list[dict[str, Any]], shard_path: Path) -> int:
    """Write a list of encoded triplet dicts to a parquet shard."""
    if not records:
        return 0
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "im1": pa.array([r["im1"] for r in records], type=pa.binary()),
        "im2": pa.array([r["im2"] for r in records], type=pa.binary()),
        "im3": pa.array([r["im3"] for r in records], type=pa.binary()),
        "t": pa.array([float(r.get("t", 0.5)) for r in records], type=pa.float32()),
        "sequence_id": pa.array([str(r["sequence_id"]) for r in records], type=pa.string()),
        "clip_name": pa.array([str(r.get("clip_name", "default")) for r in records], type=pa.string()),
    }
    table = pa.Table.from_pydict(arrays, schema=_TRIPLET_SCHEMA)
    pq.write_table(table, shard_path, compression="zstd")
    return len(records)


def _write_manifest(out_dir: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    """Attach SHA-256 checksums for all parquet shards and write `manifest.json`."""
    files_meta: dict[str, dict[str, Any]] = {}
    for shard in sorted(out_dir.rglob("*.parquet")):
        rel = str(shard.relative_to(out_dir)).replace("\\", "/")
        files_meta[rel] = {
            "sha256": compute_sha256(shard),
            "size_bytes": shard.stat().st_size,
            "num_rows": pq.read_metadata(shard).num_rows,
        }
    manifest = {
        **metadata,
        "total_size_gb": round(_dir_size_gb(out_dir), 4),
        "files": files_meta,
    }
    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def _is_val_key(key: str, val_ratio: float, seed: int) -> bool:
    """Deterministic hash-based split assignment."""
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(2**64)
    return bucket < val_ratio


def _resize_or_crop_frame(frame_rgb: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Resize/center-crop a frame to exact `(target_h, target_w)` preserving aspect ratio."""
    th, tw = target_hw
    h, w = frame_rgb.shape[:2]
    if h == th and w == tw:
        return frame_rgb

    scale = max(th / float(h), tw / float(w))
    new_w = max(tw, int(round(w * scale)))
    new_h = max(th, int(round(h * scale)))
    resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    top = (new_h - th) // 2
    left = (new_w - tw) // 2
    return np.ascontiguousarray(resized[top : top + th, left : left + tw])


def _extract_video_triplets(
    video_path: Path,
    clip_name: str,
    strides: tuple[int, ...],
    target_hw: tuple[int, int],
    codec: str,
    max_triplets_per_video: int = 12,
) -> list[dict[str, Any]]:
    """Decode triplets from a single video file using temporal windows of given strides."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    frames: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(_resize_or_crop_frame(rgb, target_hw))
    finally:
        cap.release()

    num_frames = len(frames)
    records: list[dict[str, Any]] = []
    if num_frames < 3:
        return records

    for stride in strides:
        span = 2 * stride
        if num_frames <= span:
            continue
        # Sample evenly spaced windows to avoid redundant adjacent frames.
        max_starts = num_frames - span
        step = max(1, max_starts // max(1, max_triplets_per_video // max(1, len(strides))))
        for start in range(0, max_starts, step):
            mid = start + stride
            end = start + span
            records.append(
                {
                    "im1": encode_image_bytes(frames[start], codec=codec),
                    "im2": encode_image_bytes(frames[mid], codec=codec),
                    "im3": encode_image_bytes(frames[end], codec=codec),
                    "t": 0.5,
                    "sequence_id": f"{clip_name}_s{stride}_f{start:05d}",
                    "clip_name": clip_name,
                }
            )
            if len(records) >= max_triplets_per_video:
                return records
    return records


# --- Public Streaming Preprocessors ---


def preprocess_vimeo_medium(
    out_dir: str,
    temp_dir: str,
    budget_gb: float = 6.0,
    codec: str = "jpeg95",
    val_ratio: float = 0.01,
    seed: int = 42,
    max_shards: int | None = None,
    repo_id: str = "bijinc/vimeo-90k-medium",
    token: str | None = None,
) -> dict[str, Any]:
    """Stream `bijinc/vimeo-90k-medium` shards one by one, re-encode HR, and split train/val."""
    out_path = Path(out_dir)
    tmp_path = Path(temp_dir) / "vimeo_medium_raw"
    out_path.mkdir(parents=True, exist_ok=True)
    tmp_path.mkdir(parents=True, exist_ok=True)

    api = HfApi(token=token)
    all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    train_shards = sorted(f for f in all_files if f.endswith(".parquet") and "train" in f.lower())
    if max_shards is not None:
        train_shards = train_shards[:max_shards]

    train_count = 0
    val_count = 0
    for shard_idx, remote_file in enumerate(train_shards):
        local_raw = Path(
            hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename=remote_file,
                local_dir=str(tmp_path),
                token=token,
            )
        )
        try:
            table = pq.read_table(local_raw, columns=["im1", "im2", "im3", "sequence_id"])
            train_records: list[dict[str, Any]] = []
            val_records: list[dict[str, Any]] = []
            for row_idx in range(table.num_rows):
                seq_id = str(table["sequence_id"][row_idx].as_py())
                rec = {
                    "im1": encode_image_bytes(_extract_hf_image_rgb(table["im1"][row_idx].as_py()), codec=codec),
                    "im2": encode_image_bytes(_extract_hf_image_rgb(table["im2"][row_idx].as_py()), codec=codec),
                    "im3": encode_image_bytes(_extract_hf_image_rgb(table["im3"][row_idx].as_py()), codec=codec),
                    "t": 0.5,
                    "sequence_id": seq_id,
                    "clip_name": "vimeo_medium",
                }
                if _is_val_key(seq_id, val_ratio, seed):
                    val_records.append(rec)
                else:
                    train_records.append(rec)

            train_count += _write_triplet_shard(
                train_records, out_path / "train" / f"part-{shard_idx:05d}.parquet"
            )
            val_count += _write_triplet_shard(
                val_records, out_path / "val" / f"part-{shard_idx:05d}.parquet"
            )
        finally:
            local_raw.unlink(missing_ok=True)
            _enforce_budget(out_path, budget_gb, "vimeo-90k-medium")

    shutil.rmtree(tmp_path, ignore_errors=True)
    return _write_manifest(
        out_path,
        {
            "dataset": repo_id,
            "codec": codec,
            "seed": seed,
            "val_ratio": val_ratio,
            "train_samples": train_count,
            "val_samples": val_count,
            "shards_processed": len(train_shards),
        },
    )


def preprocess_vimeo1080p(
    out_dir: str,
    temp_dir: str,
    budget_gb: float = 5.0,
    codec: str = "jpeg95",
    val_videos: int = 10,
    max_shards: int = 10,
    strides: tuple[int, ...] = (1, 2),
    target_hw: tuple[int, int] = (720, 1280),
    max_val_shards: int = 1,
    max_triplets_per_video: int = 16,
    soft_budget_ratio: float = 0.92,
    repo_id: str = "danjacobellis/vimeo1080p",
    token: str | None = None,
) -> dict[str, Any]:
    """Stream a subset of `danjacobellis/vimeo1080p` shards, decoding temp video files strictly per video."""
    out_path = Path(out_dir)
    tmp_path = Path(temp_dir) / "vimeo1080p_raw"
    out_path.mkdir(parents=True, exist_ok=True)
    tmp_path.mkdir(parents=True, exist_ok=True)

    api = HfApi(token=token)
    all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    train_shards = sorted(
        f for f in all_files if f.startswith("data/train-") and f.endswith(".parquet")
    )[:max_shards]
    val_shards = sorted(
        f for f in all_files if f.startswith("data/validation-") and f.endswith(".parquet")
    )[:max_val_shards]

    def _process_split(
        shards: list[str], split_name: str, video_limit: int | None = None
    ) -> tuple[int, int, bool]:
        total_samples = 0
        total_videos = 0
        stopped_early = False
        soft_budget_gb = budget_gb * soft_budget_ratio
        for shard_idx, remote_file in enumerate(shards):
            if split_name == "train":
                pre_used_gb = _dir_size_gb(out_path)
                if pre_used_gb >= soft_budget_gb:
                    print(
                        f"[warn] Soft budget reached for vimeo1080p/{split_name} before downloading "
                        f"{remote_file}: used {pre_used_gb:.2f} GiB >= {soft_budget_gb:.2f} GiB "
                        f"({soft_budget_ratio:.0%} of {budget_gb:.2f} GiB); stopping early."
                    )
                    stopped_early = True
                    break
            local_raw = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    filename=remote_file,
                    local_dir=str(tmp_path),
                    token=token,
                )
            )
            try:
                table = pq.read_table(local_raw, columns=["video_file", "video"])
                records: list[dict[str, Any]] = []
                for row_idx in range(table.num_rows):
                    if video_limit is not None and total_videos >= video_limit:
                        break
                    video_name = str(table["video_file"][row_idx].as_py())
                    video_bytes = table["video"][row_idx].as_py()
                    suffix = Path(video_name).suffix or ".mp4"
                    temp_vid = tmp_path / f"vid_{split_name}_{shard_idx}_{row_idx}{suffix}"
                    try:
                        temp_vid.write_bytes(bytes(video_bytes))
                        clip_id = Path(video_name).stem
                        extracted = _extract_video_triplets(
                            temp_vid,
                            clip_name=clip_id,
                            strides=strides,
                            target_hw=target_hw,
                            codec=codec,
                            max_triplets_per_video=max_triplets_per_video,
                        )
                        if extracted:
                            records.extend(extracted)
                            total_videos += 1
                    finally:
                        temp_vid.unlink(missing_ok=True)

                total_samples += _write_triplet_shard(
                    records, out_path / split_name / f"part-{shard_idx:05d}.parquet"
                )
            finally:
                local_raw.unlink(missing_ok=True)
                used_gb = _enforce_budget(out_path, budget_gb, f"vimeo1080p/{split_name}")
            if used_gb >= soft_budget_gb:
                print(
                    f"[warn] Soft budget reached for vimeo1080p/{split_name}: "
                    f"used {used_gb:.2f} GiB >= {soft_budget_gb:.2f} GiB "
                    f"({soft_budget_ratio:.0%} of {budget_gb:.2f} GiB); stopping early."
                )
                stopped_early = True
                break
            if video_limit is not None and total_videos >= video_limit:
                break
        return total_samples, total_videos, stopped_early

    val_samples, val_videos_done, val_stopped = _process_split(val_shards, "val", video_limit=val_videos)
    train_samples, train_videos, train_stopped = _process_split(train_shards, "train", video_limit=None)
    stopped_early_budget = train_stopped or val_stopped
    shutil.rmtree(tmp_path, ignore_errors=True)

    return _write_manifest(
        out_path,
        {
            "dataset": repo_id,
            "codec": codec,
            "strides": list(strides),
            "target_hw": list(target_hw),
            "split_policy": "strict_by_video",
            "max_triplets_per_video": max_triplets_per_video,
            "stopped_early_budget": stopped_early_budget,
            "train_samples": train_samples,
            "train_videos": train_videos,
            "val_samples": val_samples,
            "val_videos": val_videos_done,
        },
    )


def preprocess_vid4(
    out_dir: str,
    temp_dir: str,
    scale: int = 4,
    window_skip: int = 2,
    repo_id: str = "Iceclear/REDS4",
    filename: str = "Vid4.zip",
    token: str | None = None,
) -> dict[str, Any]:
    """Download only `Vid4.zip` from `Iceclear/REDS4` and pack lossless full-res triplets."""
    out_path = Path(out_dir)
    tmp_path = Path(temp_dir) / "vid4_raw"
    out_path.mkdir(parents=True, exist_ok=True)
    tmp_path.mkdir(parents=True, exist_ok=True)

    zip_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=filename,
            local_dir=str(tmp_path),
            token=token,
        )
    )
    records: list[dict[str, Any]] = []
    try:
        extract_dir = tmp_path / "extracted"
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        # Locate clip directories containing frame sequences (typically GT / HR folders).
        clip_dirs: list[Path] = []
        for candidate in sorted(extract_dir.rglob("*")):
            if not candidate.is_dir():
                continue
            imgs = [p for p in candidate.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS]
            if len(imgs) >= 3:
                name_lower = str(candidate).lower()
                if "lr" in name_lower or "bicubic" in name_lower:
                    continue
                clip_dirs.append(candidate)

        skip = max(1, window_skip)
        for clip_dir in clip_dirs:
            frame_files = sorted(
                p for p in clip_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
            )
            clip_name = (
                clip_dir.parent.name
                if clip_dir.name.lower() in {"gt", "hr", "truth", "original", "frames"}
                else clip_dir.name
            )
            for idx in range(skip, len(frame_files) - skip, 2):
                with Image.open(frame_files[idx - 1]) as i1, Image.open(frame_files[idx]) as i2, Image.open(
                    frame_files[idx + 1]
                ) as i3:
                    im1 = np.asarray(i1.convert("RGB"), dtype=np.uint8)
                    im2 = np.asarray(i2.convert("RGB"), dtype=np.uint8)
                    im3 = np.asarray(i3.convert("RGB"), dtype=np.uint8)
                records.append(
                    {
                        "im1": encode_image_bytes(im1, codec="png"),
                        "im2": encode_image_bytes(im2, codec="png"),
                        "im3": encode_image_bytes(im3, codec="png"),
                        "t": 0.5,
                        "sequence_id": f"{clip_name}_{idx:04d}",
                        "clip_name": clip_name,
                    }
                )
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)

    count = _write_triplet_shard(records, out_path / "vid4.parquet")
    return _write_manifest(
        out_path,
        {
            "dataset": f"{repo_id}/{filename}",
            "codec": "png",
            "scale": scale,
            "num_samples": count,
        },
    )


def preprocess_vimeo_test_full(
    out_dir: str,
    temp_dir: str,
    codec: str = "png",
    repo_id: str = "paschalc24/vimeo-90k-test-full",
    token: str | None = None,
) -> dict[str, Any]:
    """Stream `paschalc24/vimeo-90k-test-full` (3,782 Vimeo-90K-T triplets) into parquet shards."""
    out_path = Path(out_dir)
    tmp_path = Path(temp_dir) / "vimeo_test_raw"
    out_path.mkdir(parents=True, exist_ok=True)
    tmp_path.mkdir(parents=True, exist_ok=True)

    api = HfApi(token=token)
    all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    shards = sorted(f for f in all_files if f.endswith(".parquet"))

    total_samples = 0
    for shard_idx, remote_file in enumerate(shards):
        local_raw = Path(
            hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename=remote_file,
                local_dir=str(tmp_path),
                token=token,
            )
        )
        try:
            table = pq.read_table(local_raw, columns=["im1", "im2", "im3", "sequence_id"])
            records: list[dict[str, Any]] = []
            for row_idx in range(table.num_rows):
                seq_id = str(table["sequence_id"][row_idx].as_py())
                records.append(
                    {
                        "im1": encode_image_bytes(_extract_hf_image_rgb(table["im1"][row_idx].as_py()), codec=codec),
                        "im2": encode_image_bytes(_extract_hf_image_rgb(table["im2"][row_idx].as_py()), codec=codec),
                        "im3": encode_image_bytes(_extract_hf_image_rgb(table["im3"][row_idx].as_py()), codec=codec),
                        "t": 0.5,
                        "sequence_id": seq_id,
                        "clip_name": "vimeo90k_test",
                    }
                )
            total_samples += _write_triplet_shard(records, out_path / f"part-{shard_idx:05d}.parquet")
        finally:
            local_raw.unlink(missing_ok=True)

    shutil.rmtree(tmp_path, ignore_errors=True)
    return _write_manifest(
        out_path,
        {
            "dataset": repo_id,
            "codec": codec,
            "num_samples": total_samples,
            "shards_processed": len(shards),
        },
    )


def preprocess_video_folder(
    raw_dir: str,
    out_dir: str,
    split_file: str | None = None,
    budget_gb: float = 5.0,
    codec: str = "jpeg95",
    strides: tuple[int, ...] = (1, 2),
    target_hw: tuple[int, int] = (720, 1280),
    val_ratio: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Optional hook to preprocess a local folder of videos (e.g., Adobe240 / GoPro240)."""
    src_root = Path(raw_dir)
    if not src_root.is_dir():
        raise FileNotFoundError(f"Video folder not found: {src_root}")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    val_set: set[str] = set()
    if split_file and Path(split_file).is_file():
        with Path(split_file).open("r", encoding="utf-8") as fh:
            val_set = {line.strip() for line in fh if line.strip()}

    video_files = sorted(
        p for p in src_root.rglob("*") if p.is_file() and p.suffix.lower() in _VIDEO_EXTS
    )
    rng = random.Random(seed)
    if not val_set and video_files:
        shuffled = list(video_files)
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * val_ratio))) if len(shuffled) > 1 else 0
        val_set = {p.name for p in shuffled[:n_val]}

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    train_samples = 0
    val_samples = 0
    shard_idx = 0

    for vid in video_files:
        recs = _extract_video_triplets(
            vid,
            clip_name=vid.stem,
            strides=strides,
            target_hw=target_hw,
            codec=codec,
        )
        if vid.name in val_set or vid.stem in val_set:
            val_records.extend(recs)
        else:
            train_records.extend(recs)

        if len(train_records) >= 512:
            train_samples += _write_triplet_shard(
                train_records, out_path / "train" / f"part-{shard_idx:05d}.parquet"
            )
            train_records.clear()
            shard_idx += 1
            _enforce_budget(out_path, budget_gb, "video_folder")

    if train_records:
        train_samples += _write_triplet_shard(
            train_records, out_path / "train" / f"part-{shard_idx:05d}.parquet"
        )
    if val_records:
        val_samples += _write_triplet_shard(val_records, out_path / "val" / "part-00000.parquet")
    _enforce_budget(out_path, budget_gb, "video_folder")

    return _write_manifest(
        out_path,
        {
            "dataset": str(src_root),
            "codec": codec,
            "strides": list(strides),
            "target_hw": list(target_hw),
            "seed": seed,
            "train_samples": train_samples,
            "val_samples": val_samples,
            "num_videos": len(video_files),
        },
    )
