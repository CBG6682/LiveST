"""CLI for training LiteST-K (Stage 1 pretrain / Stage 2 finetune) with HF sync."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from LiveST.Data.collator import VarlenSTVSRCollator
from LiveST.Data.dataset import ParquetTripletDataset, TokenBudgetBatchSampler, VideoEvalDataset
from LiveST.Engine.checkpoint import CheckpointManager
from LiveST.Engine.evaluator import STVSREvaluator
from LiveST.Engine.trainer import STVSRTrainer
from LiveST.Models.litest_k import build_litest_k
from LiveST.Utils.config import load_config
from LiveST.Utils.env import seed_everything
from LiveST.Utils.hf_sync import HFStorageManager
from LiveST.Utils.visualize import plot_training_curves


def _worker_init_fn(worker_id: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically per DataLoader worker."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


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


def _prev_stage_is_done(
    prev_stage_local_dir: Path | None,
    prev_stage_rel_dir: str | None,
    hf: HFStorageManager | None,
) -> bool:
    """Return True if the previous stage has a `done.json` marker locally or on HF."""
    if prev_stage_local_dir is not None and (prev_stage_local_dir / "done.json").is_file():
        return True
    if hf is not None and hf.enabled and prev_stage_rel_dir is not None:
        return bool(hf.file_exists(f"{prev_stage_rel_dir}/done.json"))
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LiteST-K (Stage 1 or Stage 2).")
    parser.add_argument("--config", type=str, required=True, help="Base YAML config path.")
    parser.add_argument("--overlay", type=str, action="append", default=None, help="Overlay YAML path(s).")
    parser.add_argument("--set", dest="overrides", type=str, action="append", default=None, help="Nested key=val override.")
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1, help="Training stage (1=pretrain, 2=finetune).")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory with preprocessed parquet shards.")
    parser.add_argument("--val-dir", type=str, default=None, help="Optional validation shard directory.")
    parser.add_argument("--extra-val-dir", type=str, default=None, help="Optional secondary validation shard directory.")
    parser.add_argument("--ckpt-dir", type=str, default="Checkpoints", help="Local checkpoint root directory.")
    parser.add_argument("--assets-dir", type=str, default="Assets", help="Directory to save training curve plots.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap on training steps.")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional cap on validation samples.")
    parser.add_argument("--resume", dest="resume", action="store_true", default=None, help="Enable resume from checkpoint.")
    parser.add_argument("--no-resume", dest="resume", action="store_false", default=None, help="Start fresh for this stage.")
    parser.add_argument(
        "--require-prev-done",
        action="store_true",
        default=False,
        help="Abort Stage 2 if Stage 1 done.json is missing locally and on HF.",
    )
    parser.add_argument("--smoke-test", action="store_true", help="Run a short 2-step smoke check.")
    args = parser.parse_args()

    overrides = _parse_overrides(args.overrides)
    cfg = load_config(args.config, overlay_paths=args.overlay, overrides=overrides)
    if args.resume is not None:
        cfg.train.resume = bool(args.resume)

    if args.smoke_test:
        args.max_steps = 2
        cfg.train.log_every_steps = 1
        cfg.train.val_every_steps = 2
        cfg.train.val_every_steps_stage2 = 2
        cfg.train.ckpt_every_steps = 2
        cfg.train.resume = False

    seed_everything(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    stage_name = f"stage{args.stage}"
    stage_rel_dir = f"checkpoints/track_{cfg.model.track.lower()}/{cfg.model.model_size}/{cfg.train.run_name}/{stage_name}"
    prev_stage_local_dir = (
        Path(args.ckpt_dir) / cfg.train.run_name / "stage1"
        if args.stage == 2
        else None
    )
    prev_stage_rel_dir = (
        f"checkpoints/track_{cfg.model.track.lower()}/{cfg.model.model_size}/{cfg.train.run_name}/stage1"
        if args.stage == 2
        else None
    )

    hf = HFStorageManager(cfg.hf) if cfg.hf.enabled else None
    if args.stage == 2 and args.require_prev_done:
        if not _prev_stage_is_done(prev_stage_local_dir, prev_stage_rel_dir, hf):
            raise RuntimeError(
                "Stage 1 has not completed (stage1/done.json missing locally and on HF). "
                "Resume Stage 1 to completion before running Stage 2."
            )
    ckpt_dir = Path(args.ckpt_dir) / cfg.train.run_name / stage_name
    ckpt_manager = CheckpointManager(local_dir=ckpt_dir, hf_manager=hf, stage_rel_dir=stage_rel_dir)

    crop_sizes = cfg.data.crop_sizes_stage1 if args.stage == 1 else cfg.data.crop_sizes_stage2
    token_budget = cfg.train.token_budget_stage1 if args.stage == 1 else cfg.train.token_budget_stage2

    train_ds = ParquetTripletDataset(
        data_dir=args.data_dir,
        split="train",
        crop_sizes=crop_sizes,
        augment=True,
        seed=cfg.train.seed,
    )
    sampler = TokenBudgetBatchSampler(
        num_samples=len(train_ds),
        crop_sizes=crop_sizes,
        token_budget=token_budget,
        track=cfg.model.track,
        patch_size=cfg.model.patch_size,
        seed=cfg.train.seed,
        shuffle=True,
        shard_offsets=train_ds.shard_offsets,
    )
    collator = VarlenSTVSRCollator(
        track=cfg.model.track,
        patch_size=cfg.model.patch_size,
        dtype=torch.float16 if use_amp else torch.float32,
        include_gt=True,
        interp_kv_stride=cfg.model.interp_kv_stride,
    )
    loader_gen = torch.Generator().manual_seed(cfg.train.seed)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=cfg.data.num_workers,
        collate_fn=collator,
        pin_memory=False,
        worker_init_fn=_worker_init_fn,
        generator=loader_gen,
    )

    val_ds = VideoEvalDataset(args.val_dir, split="val") if args.val_dir else None
    extra_val_ds = VideoEvalDataset(args.extra_val_dir, split="val") if args.extra_val_dir else None
    model = build_litest_k(cfg.model)
    evaluator = (
        STVSREvaluator(cfg.model, cfg.eval, device=device)
        if (val_ds is not None or extra_val_ds is not None)
        else None
    )

    trainer = STVSRTrainer(
        cfg=cfg,
        model=model,
        ckpt_manager=ckpt_manager,
        stage=args.stage,
        device=device,
        evaluator=evaluator,
    )
    summary = trainer.fit(
        train_loader=train_loader,
        val_dataset=val_ds,
        max_steps=args.max_steps,
        max_val_samples=args.max_val_samples,
        prev_stage_rel_dir=prev_stage_rel_dir,
        sampler=sampler,
        prev_stage_local_dir=prev_stage_local_dir,
        extra_val_dataset=extra_val_ds,
    )

    assets_dir = Path(args.assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)
    plot_path = assets_dir / f"train_{cfg.train.run_name}_{stage_name}.png"
    plot_training_curves(
        summary.get("history", []),
        out_path=plot_path,
        title=f"LiteST-K ({cfg.train.run_name} - {stage_name})",
    )
    summary["curve_plot"] = str(plot_path)
    summary_path = assets_dir / f"train_{cfg.train.run_name}_{stage_name}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["summary_json"] = str(summary_path)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
