"""CLI for running LiteST-K inference on an LR image pair."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from LiveST.Engine.evaluator import STVSREvaluator
from LiveST.Models.litest_k import build_litest_k
from LiveST.Utils.config import load_config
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


def _strip_hf_prefix(rel_path: str, prefix: str) -> str:
    """Strip a duplicated configured HF prefix from a relative path."""
    clean = rel_path.strip("/")
    norm_prefix = prefix.strip("/")
    if norm_prefix and clean.startswith(f"{norm_prefix}/"):
        return clean[len(norm_prefix) + 1 :]
    return clean


def _load_rgb_tensor(path: str | Path) -> torch.Tensor:
    """Read an image file into a uint8 `(3, H, W)` RGB tensor."""
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()


def _save_rgb_tensor(tensor: torch.Tensor, path: str | Path) -> None:
    """Save a `(3, H, W)` float `[0, 1]` RGB tensor as an image file."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.round(tensor.detach().cpu().permute(1, 2, 0).numpy() * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LiteST-K inference on a pair of LR frames.")
    parser.add_argument("--config", type=str, required=True, help="Base YAML config path.")
    parser.add_argument("--overlay", type=str, action="append", default=None, help="Overlay YAML path(s).")
    parser.add_argument("--set", dest="overrides", type=str, action="append", default=None, help="Nested key=val override.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint dir or `.safetensors` file.")
    parser.add_argument(
        "--hf-ckpt-rel",
        type=str,
        default=None,
        help="Optional HF relative checkpoint directory to download if --ckpt is missing locally.",
    )
    parser.add_argument("--frame0", type=str, required=True, help="Path to first LR frame (t=0).")
    parser.add_argument("--frame1", type=str, required=True, help="Path to second LR frame (t=1).")
    parser.add_argument("--t", type=float, default=0.5, help="Interpolation timestamp in [0, 1].")
    parser.add_argument("--out-dir", type=str, default="Assets/infer_out", help="Output directory for SR frames.")
    parser.add_argument("--use-ema", action="store_true", help="Load `ema.safetensors` when passing a directory.")
    args = parser.parse_args()

    cfg = load_config(args.config, overlay_paths=args.overlay, overrides=_parse_overrides(args.overrides))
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
            hf_ckpt_rel = _strip_hf_prefix(args.hf_ckpt_rel, cfg.hf.prefix)
            print(f"[pull] Downloading checkpoint {hf_ckpt_rel} -> {dest_dir}")
            hf.download_folder(hf_ckpt_rel, dest_dir)
    if ckpt_path.is_dir():
        fname = "ema.safetensors" if args.use_ema and (ckpt_path / "ema.safetensors").is_file() else "model.safetensors"
        weights_path = ckpt_path / fname
    else:
        weights_path = ckpt_path
    if not weights_path.is_file():
        raise FileNotFoundError(f"Checkpoint weights file not found: {weights_path}")

    model.load_state_dict(load_file(str(weights_path), device="cpu"), strict=True)
    model.to(device)
    model.eval()

    sample = {
        "lr_t": _load_rgb_tensor(args.frame0),
        "lr_t1": _load_rgb_tensor(args.frame1),
        "t": float(args.t),
    }
    evaluator = STVSREvaluator(cfg.model, cfg.eval, device=device)
    pred_t, pred_mid, pred_t1 = evaluator.predict_sample(model, sample)

    out_dir = Path(args.out_dir)
    _save_rgb_tensor(pred_t, out_dir / "sr_t0.png")
    _save_rgb_tensor(pred_mid, out_dir / f"sr_mid_t{args.t:.2f}.png")
    _save_rgb_tensor(pred_t1, out_dir / "sr_t1.png")
    print(f"Saved 3 SR frames to {out_dir}")


if __name__ == "__main__":
    main()
