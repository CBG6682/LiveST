"""CLI for full-resolution STVSR evaluation and qualitative Success/Failure visualization."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from LiveST.Data.dataset import VideoEvalDataset
from LiveST.Engine.evaluator import STVSREvaluator
from LiveST.Models.litest_k import build_litest_k
from LiveST.Utils.config import load_config
from LiveST.Utils.env import seed_everything
from LiveST.Utils.hf_sync import HFStorageManager
from LiveST.Utils.visualize import plot_success_failure_cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LiteST-K on a validation/test dataset.")
    parser.add_argument("--config", type=str, required=True, help="Base YAML config path.")
    parser.add_argument("--overlay", type=str, action="append", default=None, help="Overlay YAML path(s).")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint dir or `.safetensors` file.")
    parser.add_argument(
        "--hf-ckpt-rel",
        type=str,
        default=None,
        help="Optional HF relative checkpoint directory to download if --ckpt is missing locally.",
    )
    parser.add_argument("--data-dir", type=str, required=True, help="Directory with eval parquet shards.")
    parser.add_argument("--split", type=str, default=None, help="Optional split subdir (e.g., val, test).")
    parser.add_argument("--use-ema", action="store_true", help="Load `ema.safetensors` instead of `model.safetensors`.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on evaluated samples.")
    parser.add_argument("--visualize", action="store_true", help="Export Success/Failure comparison image.")
    parser.add_argument("--out-json", type=str, default=None, help="Optional path to save metrics JSON.")
    parser.add_argument("--out-vis", type=str, default="Assets/eval_cases.png", help="Output path for visualization PNG.")
    args = parser.parse_args()

    cfg = load_config(args.config, overlay_paths=args.overlay)
    seed_everything(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_litest_k(cfg.model)
    ckpt_path = Path(args.ckpt)
    if args.hf_ckpt_rel and cfg.hf.enabled:
        has_local = ckpt_path.is_file() or (
            ckpt_path.is_dir()
            and ((ckpt_path / "model.safetensors").is_file() or (ckpt_path / "ema.safetensors").is_file())
        )
        if not has_local:
            dest_dir = ckpt_path.parent if ckpt_path.suffix == ".safetensors" else ckpt_path
            hf = HFStorageManager(cfg.hf)
            print(f"[pull] Downloading checkpoint {args.hf_ckpt_rel} -> {dest_dir}")
            hf.download_folder(args.hf_ckpt_rel, dest_dir)

    if ckpt_path.is_dir():
        fname = "ema.safetensors" if args.use_ema and (ckpt_path / "ema.safetensors").is_file() else "model.safetensors"
        weights_path = ckpt_path / fname
    else:
        weights_path = ckpt_path
    if not weights_path.is_file():
        raise FileNotFoundError(f"Checkpoint weights file not found: {weights_path}")

    state_dict = load_file(str(weights_path), device="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    dataset = VideoEvalDataset(args.data_dir, split=args.split)
    evaluator = STVSREvaluator(cfg.model, cfg.eval, device=device)
    results = evaluator.evaluate(
        model,
        dataset,
        max_samples=args.max_samples,
        collect_vis=args.visualize,
    )

    if args.visualize and "vis_records" in results:
        records = results.pop("vis_records")
        plot_path = plot_success_failure_cases(
            records,
            out_path=args.out_vis,
            top_k=cfg.eval.vis_top_k,
            title=f"LiteST-K ({cfg.model.model_size}, Track {cfg.model.track}) Qualitative Cases",
        )
        results["vis_path"] = str(plot_path)

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with out_json.open("w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
