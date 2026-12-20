"""CLI to run streaming preprocessing for LiveST datasets and optionally sync to HuggingFace."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from LiveST.Data.preprocessing import (
    preprocess_vid4,
    preprocess_video_folder,
    preprocess_vimeo1080p,
    preprocess_vimeo_medium,
    preprocess_vimeo_test_full,
)
from LiveST.Utils.config import load_config
from LiveST.Utils.env import check_disk_budget
from LiveST.Utils.hf_sync import HFStorageManager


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess LiveST datasets with disk budgets.")
    parser.add_argument("--config", type=str, default="Configs/base_track_a.yaml")
    parser.add_argument("--overlay", type=str, nargs="*", default=None)
    parser.add_argument("--set", dest="overrides", type=str, action="append", default=None, help="Nested key=val override.")
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=["all"],
        choices=["all", "vimeo_medium", "vimeo1080p", "vid4", "vimeo_test_full", "adobe240", "gopro240"],
    )
    parser.add_argument("--out-root", type=str, default=None, help="Override output root directory.")
    parser.add_argument("--temp-dir", type=str, default=None, help="Override temporary download directory.")
    parser.add_argument("--pull-hf", action="store_true", help="Pull existing preprocessed datasets from HF Hub.")
    parser.add_argument(
        "--pull-only",
        action="store_true",
        help="Only use local or HF-pulled datasets; fail instead of preprocessing if missing.",
    )
    parser.add_argument("--upload-hf", action="store_true", help="Upload processed datasets to HF Hub.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip datasets that already have manifest.json.")
    return parser.parse_args()


def _maybe_pull_hf(hf: HFStorageManager, local_dir: Path, dataset_name: str) -> bool:
    """Download `data/<dataset_name>` from HF Hub if its manifest exists remotely."""
    if not hf.enabled:
        return False
    remote_manifest = f"data/{dataset_name}/manifest.json"
    try:
        if not hf.file_exists(remote_manifest):
            return False
        print(f"[pull] Downloading data/{dataset_name} from {hf.repo_id} -> {local_dir}")
        hf.download_folder(f"data/{dataset_name}", local_dir)
        return (local_dir / "manifest.json").is_file()
    except Exception as exc:
        print(f"[warn] Could not pull {dataset_name} from HF: {exc}")
        return False


def _should_skip_dataset(
    dest: Path,
    dataset_name: str,
    hf: HFStorageManager,
    skip_existing: bool,
    pull_hf: bool,
    pull_only: bool = False,
) -> bool:
    if (dest / "manifest.json").is_file():
        if skip_existing or pull_only:
            print(f"[skip] {dest} already preprocessed.")
            return True
        return False
    if pull_hf and _maybe_pull_hf(hf, dest, dataset_name):
        print(f"[skip] Pulled {dataset_name} from HF Hub.")
        return True
    if pull_only:
        raise RuntimeError(
            f"Dataset '{dataset_name}' is missing locally at {dest} and could not be pulled from HF Hub. "
            "Run preprocessing in probe.ipynb with --upload-hf first."
        )
    return False


def _maybe_upload(hf: HFStorageManager, local_dir: Path, dataset_name: str) -> None:
    if not hf.enabled:
        return
    if not hf.has_token:
        print(f"[warn] HF token not set; skipping upload for {dataset_name}.")
        return
    hf.ensure_repo()
    remote_dir = f"data/{dataset_name}"
    hf.upload_folder(local_dir, remote_dir, commit_message=f"data: upload {dataset_name}")
    print(f"[ok] Uploaded {dataset_name} -> {hf.repo_id}/{hf._remote_path(remote_dir)}")


def main() -> None:
    args = parse_args()
    overrides = _parse_overrides(args.overrides)
    cfg = load_config(args.config, overlay_paths=args.overlay, overrides=overrides)
    data_cfg = cfg.data

    out_root = Path(args.out_root) if args.out_root else Path(data_cfg.working_dir) / "data"
    temp_dir = Path(args.temp_dir) if args.temp_dir else Path(data_cfg.temp_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)

    disk_report = check_disk_budget(
        paths=[str(data_cfg.working_dir), str(temp_dir), "/kaggle/input"],
        max_working_gb=data_cfg.max_working_gb,
        strict=True,
    )
    print(f"[disk] working_used_gb={disk_report['working_used_gb']:.2f} / {data_cfg.max_working_gb:.2f} GiB")

    token = os.environ.get(cfg.hf.token_secret_name)
    hf = HFStorageManager(cfg.hf, token=token)
    selected = set(args.datasets)
    run_all = "all" in selected
    scale = 4 if cfg.model.track == "A" else 2

    summaries: dict[str, dict] = {}

    if run_all or "vimeo_medium" in selected:
        dest = out_root / "vimeo_medium"
        if not _should_skip_dataset(dest, "vimeo_medium", hf, args.skip_existing, args.pull_hf, pull_only=args.pull_only):
            print("[run] Preprocessing bijinc/vimeo-90k-medium...")
            summaries["vimeo_medium"] = preprocess_vimeo_medium(
                out_dir=str(dest),
                temp_dir=str(temp_dir),
                budget_gb=data_cfg.data_budget_stage1_gb,
                codec=data_cfg.hr_codec,
                val_ratio=data_cfg.val_ratio_vimeo,
                seed=cfg.train.seed,
                max_shards=data_cfg.stage1_max_shards,
                repo_id=data_cfg.stage1_dataset,
                token=token,
            )
            if args.upload_hf:
                _maybe_upload(hf, dest, "vimeo_medium")

    if run_all or "vimeo1080p" in selected:
        dest = out_root / "vimeo1080p"
        if not _should_skip_dataset(dest, "vimeo1080p", hf, args.skip_existing, args.pull_hf, pull_only=args.pull_only):
            print("[run] Preprocessing danjacobellis/vimeo1080p...")
            summaries["vimeo1080p"] = preprocess_vimeo1080p(
                out_dir=str(dest),
                temp_dir=str(temp_dir),
                budget_gb=data_cfg.data_budget_stage2_gb,
                codec=data_cfg.hr_codec,
                max_shards=data_cfg.stage2_max_train_shards,
                max_val_shards=data_cfg.stage2_max_val_shards,
                strides=data_cfg.stage2_strides,
                target_hw=data_cfg.stage2_target_hw,
                max_triplets_per_video=data_cfg.stage2_max_triplets_per_video,
                repo_id=data_cfg.stage2_dataset,
                token=token,
            )
            if args.upload_hf:
                _maybe_upload(hf, dest, "vimeo1080p")

    if run_all or "vid4" in selected:
        dest = out_root / "vid4"
        if not _should_skip_dataset(dest, "vid4", hf, args.skip_existing, args.pull_hf, pull_only=args.pull_only):
            print("[run] Preprocessing Vid4...")
            summaries["vid4"] = preprocess_vid4(
                out_dir=str(dest),
                temp_dir=str(temp_dir),
                scale=scale,
                repo_id=data_cfg.eval_vid4_repo,
                filename=data_cfg.eval_vid4_file,
                token=token,
                window_skip=cfg.eval.vid4_window_skip,
            )
            if args.upload_hf:
                _maybe_upload(hf, dest, "vid4")

    if run_all or "vimeo_test_full" in selected:
        dest = out_root / "vimeo_test_full"
        if not _should_skip_dataset(dest, "vimeo_test_full", hf, args.skip_existing, args.pull_hf, pull_only=args.pull_only):
            print("[run] Preprocessing paschalc24/vimeo-90k-test-full...")
            summaries["vimeo_test_full"] = preprocess_vimeo_test_full(
                out_dir=str(dest),
                temp_dir=str(temp_dir),
                codec="png",
                repo_id=data_cfg.eval_vimeo_test_repo,
                token=token,
            )
            if args.upload_hf:
                _maybe_upload(hf, dest, "vimeo_test_full")

    # Optional external local video datasets (Kaggle paths).
    for opt_name, opt_path in (
        ("adobe240", data_cfg.kaggle_adobe240_path),
        ("gopro240", data_cfg.kaggle_gopro240_path),
    ):
        if (run_all or opt_name in selected) and opt_path:
            dest = out_root / opt_name
            if _should_skip_dataset(dest, opt_name, hf, args.skip_existing, args.pull_hf, pull_only=args.pull_only):
                continue
            print(f"[run] Preprocessing optional local video folder: {opt_name} ({opt_path})")
            summaries[opt_name] = preprocess_video_folder(
                raw_dir=opt_path,
                out_dir=str(dest),
                split_file=None,
                budget_gb=data_cfg.data_budget_stage2_gb,
                codec=data_cfg.hr_codec,
                strides=data_cfg.stage2_strides,
                target_hw=data_cfg.stage2_target_hw,
                seed=cfg.train.seed,
            )
            if args.upload_hf:
                _maybe_upload(hf, dest, opt_name)

    if summaries:
        print(json.dumps(summaries, indent=2))
    else:
        print("[done] Nothing to preprocess.")


if __name__ == "__main__":
    main()
