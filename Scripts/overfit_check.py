"""Single-batch overfit diagnostic with per-module gradient norms and bicubic comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from varlen_convolution import varlen_patches_to_images

from Benchmark.baselines import BicubicBaseline
from LiveST.Data.collator import VarlenSTVSRCollator
from LiveST.Data.dataset import VideoEvalDataset
from LiveST.Models.litest_k import build_litest_k
from LiveST.Modules.losses import LiteSTKLoss
from LiveST.Utils.config import load_config
from LiveST.Utils.env import seed_everything
from LiveST.Utils.metrics import compute_psnr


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


def _resolve_eval_split(data_dir: str | Path, split: str | None) -> str | None:
    """Resolve parquet split directory, auto-detecting `val` or `train` when needed."""
    if split is not None:
        return split
    root = Path(data_dir)
    if any(root.glob("*.parquet")):
        return None
    for candidate in ("val", "train"):
        cand_dir = root / candidate
        if cand_dir.is_dir() and any(cand_dir.glob("*.parquet")):
            return candidate
    return None


def _center_crop(img: Tensor, crop_size: int) -> Tensor:
    """Center-crop a `[C, H, W]` image tensor to `(crop_size, crop_size)`."""
    if img.ndim != 3:
        raise ValueError(f"Expected [C, H, W] image tensor, got shape {tuple(img.shape)}.")
    _, h, w = img.shape
    ch = min(int(crop_size), h)
    cw = min(int(crop_size), w)
    top = (h - ch) // 2
    left = (w - cw) // 2
    return img[:, top : top + ch, left : left + cw].contiguous()


def _make_synthetic_samples(num_samples: int, crop_size: int, seed: int) -> list[dict[str, Any]]:
    """Generate deterministic textured synthetic triplets when no parquet data is available."""
    gen = torch.Generator().manual_seed(int(seed))
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, crop_size, dtype=torch.float32),
        torch.linspace(0.0, 1.0, crop_size, dtype=torch.float32),
        indexing="ij",
    )
    samples: list[dict[str, Any]] = []
    for i in range(num_samples):
        phase = float(i) * 0.7
        shift = 0.08 + 0.04 * float(i % 3)
        im1 = torch.stack(
            [
                0.5 + 0.4 * torch.sin(10.0 * xx + phase),
                0.5 + 0.4 * torch.cos(10.0 * yy + phase),
                0.5 + 0.3 * torch.sin(6.0 * (xx + yy) + phase),
            ],
            dim=0,
        )
        im2 = torch.stack(
            [
                0.5 + 0.4 * torch.sin(10.0 * (xx + 0.5 * shift) + phase),
                0.5 + 0.4 * torch.cos(10.0 * (yy + 0.5 * shift) + phase),
                0.5 + 0.3 * torch.sin(6.0 * (xx + yy + shift) + phase),
            ],
            dim=0,
        )
        im3 = torch.stack(
            [
                0.5 + 0.4 * torch.sin(10.0 * (xx + shift) + phase),
                0.5 + 0.4 * torch.cos(10.0 * (yy + shift) + phase),
                0.5 + 0.3 * torch.sin(6.0 * (xx + yy + 2.0 * shift) + phase),
            ],
            dim=0,
        )
        noise = 0.02 * torch.randn((3, crop_size, crop_size), generator=gen, dtype=torch.float32)
        samples.append(
            {
                "im1": (im1 + noise).clamp(0.0, 1.0),
                "im2": (im2 + noise).clamp(0.0, 1.0),
                "im3": (im3 + noise).clamp(0.0, 1.0),
                "t": 0.5,
                "sample_id": f"synthetic_{i:02d}",
                "clip_name": "synthetic",
            }
        )
    return samples


def _load_samples(
    data_dir: str | Path,
    split: str | None,
    num_samples: int,
    crop_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], str]:
    """Load `num_samples` center-cropped triplets from parquet shards, or fall back to synthetic."""
    resolved_split = _resolve_eval_split(data_dir, split)
    try:
        ds = VideoEvalDataset(data_dir, split=resolved_split)
        if len(ds) == 0:
            raise ValueError("Evaluation dataset is empty.")
        n = min(int(num_samples), len(ds))
        samples: list[dict[str, Any]] = []
        for idx in range(n):
            raw = ds[idx]
            samples.append(
                {
                    "im1": _center_crop(raw["im1"], crop_size),
                    "im2": _center_crop(raw["im2"], crop_size),
                    "im3": _center_crop(raw["im3"], crop_size),
                    "t": float(raw.get("t", 0.5)),
                    "sample_id": str(raw.get("sample_id", f"sample_{idx:02d}")),
                    "clip_name": str(raw.get("clip_name", "default")),
                }
            )
        source = f"parquet:{resolved_split or 'root'}"
        return samples, source
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[WARN] Could not load dataset from {data_dir!r} ({exc}); using synthetic triplets.")
        return _make_synthetic_samples(num_samples, crop_size, seed), "synthetic"


def _module_grad_norm(modules: list[nn.Module | None]) -> float:
    """Compute combined L2 gradient norm across a list of optional modules in FP32."""
    total_sq = 0.0
    found = False
    for mod in modules:
        if mod is None:
            continue
        for param in mod.parameters():
            if param.grad is None:
                continue
            g = param.grad.detach().float()
            total_sq += float(torch.sum(g * g).item())
            found = True
    return float(total_sq**0.5) if found else 0.0


def _collect_branch_grad_norms(model: nn.Module) -> dict[str, float]:
    """Measure L2 gradient norm for each architectural branch of LiteST-K."""
    dec = model.decoder
    groups: dict[str, list[nn.Module | None]] = {
        "stem": [
            getattr(model, "patch_embed", None),
            getattr(model, "stem_act", None),
            getattr(model, "stem_refine", None),
            getattr(model, "stem_refine_act", None),
            getattr(model, "track_entry", None),
            getattr(model, "entry_act", None),
        ],
        "trunk": [getattr(model, "trunk", None)],
        "interpolator": [getattr(model, "interpolator", None)],
        "decoder_up1_mixer": [
            getattr(dec, "skip_proj", None),
            getattr(dec, "up_conv1", None),
            getattr(dec, "mixers", None),
        ],
        "decoder_refine": [
            getattr(dec, "refine", None),
            getattr(dec, "refine_act", None),
        ],
        "decoder_up2": [getattr(dec, "up_conv2", None)],
        "mid_bic_conv": [getattr(dec, "mid_bic_conv", None)],
        "aux_lr_head": [getattr(model, "aux_lr_head", None)],
        "aux_enc_head": [getattr(model, "aux_enc_head", None)],
    }
    return {name: _module_grad_norm(mods) for name, mods in groups.items()}


def _compute_bicubic_psnr(
    samples: list[dict[str, Any]],
    track: str,
    crop_border: int,
    use_y_channel: bool,
) -> tuple[float, float]:
    """Compute mean center and endpoint PSNR for BicubicBaseline on the fixed samples."""
    baseline = BicubicBaseline(track=track, device="cpu")
    center_scores: list[float] = []
    end_scores: list[float] = []
    for sample in samples:
        pred_t, pred_mid, pred_t1 = baseline(sample)
        center_scores.append(
            compute_psnr(pred_mid, sample["im2"], crop_border=crop_border, use_y_channel=use_y_channel)
        )
        end_scores.append(
            0.5
            * (
                compute_psnr(pred_t, sample["im1"], crop_border=crop_border, use_y_channel=use_y_channel)
                + compute_psnr(pred_t1, sample["im3"], crop_border=crop_border, use_y_channel=use_y_channel)
            )
        )
    return float(sum(center_scores) / len(center_scores)), float(sum(end_scores) / len(end_scores))


@torch.inference_mode()
def _evaluate_batch_psnr(
    model: nn.Module,
    batch: Any,
    samples: list[dict[str, Any]],
    patch_size: int,
    use_amp: bool,
    crop_border: int,
    use_y_channel: bool,
) -> tuple[float, float]:
    """Evaluate model center and endpoint PSNR on the fixed overfit batch."""
    was_training = model.training
    model.eval()

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        out = model(batch)

    preds_t = varlen_patches_to_images(
        out.pred_t.float(), out.cu_hr_b, out.hw_hr_b, patch_size=patch_size, orig_hw=batch.orig_hr_hw
    )
    preds_mid = varlen_patches_to_images(
        out.pred_mid.float(), out.cu_hr_b, out.hw_hr_b, patch_size=patch_size, orig_hw=batch.orig_hr_hw
    )
    preds_t1 = varlen_patches_to_images(
        out.pred_t1.float(), out.cu_hr_b, out.hw_hr_b, patch_size=patch_size, orig_hw=batch.orig_hr_hw
    )

    center_scores: list[float] = []
    end_scores: list[float] = []
    for i, sample in enumerate(samples):
        pt = preds_t[i].clamp(0.0, 1.0).cpu()
        pm = preds_mid[i].clamp(0.0, 1.0).cpu()
        pt1 = preds_t1[i].clamp(0.0, 1.0).cpu()
        center_scores.append(
            compute_psnr(pm, sample["im2"], crop_border=crop_border, use_y_channel=use_y_channel)
        )
        end_scores.append(
            0.5
            * (
                compute_psnr(pt, sample["im1"], crop_border=crop_border, use_y_channel=use_y_channel)
                + compute_psnr(pt1, sample["im3"], crop_border=crop_border, use_y_channel=use_y_channel)
            )
        )

    if was_training:
        model.train()
    return float(sum(center_scores) / len(center_scores)), float(sum(end_scores) / len(end_scores))


def run_overfit_check(
    config_path: str,
    overlay_paths: list[str] | None,
    overrides: dict[str, Any] | None,
    data_dir: str,
    split: str | None = None,
    steps: int = 100,
    lr: float = 5e-4,
    num_samples: int = 2,
    crop_size: int = 128,
    out_json: str = "Assets/overfit_check.json",
) -> dict[str, Any]:
    """Run a 1-batch overfit diagnostic and write a JSON report comparing against Bicubic."""
    cfg = load_config(config_path, overlay_paths=overlay_paths, overrides=overrides)
    seed_everything(cfg.train.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    batch_dtype = torch.float16 if use_amp else torch.float32

    samples, data_source = _load_samples(
        data_dir=data_dir,
        split=split,
        num_samples=num_samples,
        crop_size=crop_size,
        seed=cfg.train.seed,
    )

    # Measure zero-parameter bicubic baseline on the exact same samples.
    bicubic_psnr_center, bicubic_psnr_end = _compute_bicubic_psnr(
        samples=samples,
        track=cfg.model.track,
        crop_border=cfg.eval.crop_border,
        use_y_channel=cfg.eval.use_y_channel,
    )

    collator = VarlenSTVSRCollator(
        track=cfg.model.track,
        patch_size=cfg.model.patch_size,
        dtype=batch_dtype,
        include_gt=True,
        interp_kv_stride=cfg.model.interp_kv_stride,
    )
    batch = collator(samples).to(device)
    bic_mid = batch.bicubic_3b[batch.l_hr_2b :].float()

    model = build_litest_k(cfg.model).to(device)
    criterion = LiteSTKLoss(cfg.train).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(lr),
        betas=(0.9, 0.99),
        weight_decay=0.0,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    log_steps = {1, 20, 50, steps}
    interval = max(1, steps // 5)
    log_steps.update(range(interval, steps + 1, interval))

    skipped_steps = 0
    history: list[dict[str, Any]] = []

    print(
        f"[overfit_check] source={data_source} samples={len(samples)} crop={crop_size} "
        f"device={device.type} amp={use_amp} steps={steps} lr={lr:.2e}"
    )
    print(
        f"[overfit_check] Bicubic baseline: center={bicubic_psnr_center:.4f} dB, "
        f"end={bicubic_psnr_end:.4f} dB"
    )

    model.train()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            outputs = model(batch)
            loss, logs = criterion(outputs, batch, stage=1)

        with torch.no_grad():
            res_abs_mean = float((outputs.pred_mid.float() - bic_mid).abs().mean().item())

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        should_log = step in log_steps
        grad_norms = _collect_branch_grad_norms(model) if should_log else None

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(cfg.train.grad_clip))
        prev_scale = float(scaler.get_scale()) if use_amp else 1.0
        scaler.step(optimizer)
        scaler.update()
        new_scale = float(scaler.get_scale()) if use_amp else 1.0
        if use_amp and new_scale < prev_scale:
            skipped_steps += 1

        if should_log and grad_norms is not None:
            loss_aux_enc = float(logs.get("loss_aux_enc", 0.0))
            loss_edge = float(logs.get("loss_edge", 0.0))
            loss_fft = float(logs.get("loss_fft", 0.0))
            record = {
                "step": step,
                "loss_total": logs["loss_total"],
                "loss_t": logs["loss_t"],
                "loss_mid": logs["loss_mid"],
                "loss_aux_lr": logs["loss_aux_lr"],
                "loss_aux_enc": loss_aux_enc,
                "loss_edge": loss_edge,
                "loss_fft": loss_fft,
                "res_abs_mean": res_abs_mean,
                "grad_scale": new_scale,
                "skipped_steps": skipped_steps,
                "grad_norms": grad_norms,
            }
            history.append(record)
            gnorm_str = " ".join(f"{k}={v:.3e}" for k, v in grad_norms.items())
            print(
                f"step {step:3d}/{steps} | loss={logs['loss_total']:.5f} "
                f"(t={logs['loss_t']:.5f}, mid={logs['loss_mid']:.5f}, aux={logs['loss_aux_lr']:.5f}, "
                f"enc={loss_aux_enc:.5f}, edge={loss_edge:.5f}, fft={loss_fft:.5f}) "
                f"| res_abs={res_abs_mean:.5f} | scale={new_scale:.2g} skip={skipped_steps} "
                f"| {gnorm_str}"
            )

    final_psnr_center, final_psnr_end = _evaluate_batch_psnr(
        model=model,
        batch=batch,
        samples=samples,
        patch_size=cfg.model.patch_size,
        use_amp=use_amp,
        crop_border=cfg.eval.crop_border,
        use_y_channel=cfg.eval.use_y_channel,
    )
    gain_center_db = final_psnr_center - bicubic_psnr_center
    gain_end_db = final_psnr_end - bicubic_psnr_end
    status = "PASS" if gain_center_db >= 1.0 else "WARN"

    report: dict[str, Any] = {
        "status": status,
        "data_source": data_source,
        "num_samples": len(samples),
        "crop_size": int(crop_size),
        "steps": int(steps),
        "lr": float(lr),
        "device": device.type,
        "amp_fp16": use_amp,
        "skipped_steps": int(skipped_steps),
        "bicubic_psnr_center": bicubic_psnr_center,
        "bicubic_psnr_end": bicubic_psnr_end,
        "final_psnr_center": final_psnr_center,
        "final_psnr_end": final_psnr_end,
        "gain_center_db": gain_center_db,
        "gain_end_db": gain_end_db,
        "history": history,
    }

    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== OVERFIT CHECK SUMMARY ===")
    print(f"Status          : {status}")
    print(f"Bicubic Center  : {bicubic_psnr_center:.4f} dB")
    print(f"Final Center    : {final_psnr_center:.4f} dB (gain: {gain_center_db:+.4f} dB)")
    print(f"Bicubic End     : {bicubic_psnr_end:.4f} dB")
    print(f"Final End       : {final_psnr_end:.4f} dB (gain: {gain_end_db:+.4f} dB)")
    print(f"Skipped Steps   : {skipped_steps}")
    print(f"Report Saved    : {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a 1-batch overfit check and log per-module gradient norms."
    )
    parser.add_argument("--config", type=str, required=True, help="Base YAML config path.")
    parser.add_argument(
        "--overlay", type=str, action="append", default=None, help="Overlay YAML path(s)."
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        type=str,
        action="append",
        default=None,
        help="Nested key=val override.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Directory containing preprocessed parquet evaluation shards.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Optional split subdir (auto-detects val/train if root has no *.parquet).",
    )
    parser.add_argument("--steps", type=int, default=100, help="Number of overfit steps.")
    parser.add_argument("--lr", type=float, default=5e-4, help="AdamW learning rate.")
    parser.add_argument(
        "--num-samples", type=int, default=2, help="Number of fixed triplets in the single batch."
    )
    parser.add_argument("--crop-size", type=int, default=128, help="Center crop size (square).")
    parser.add_argument(
        "--out-json",
        type=str,
        default="Assets/overfit_check.json",
        help="Output JSON report path.",
    )
    args = parser.parse_args()

    overrides = _parse_overrides(args.overrides)
    run_overfit_check(
        config_path=args.config,
        overlay_paths=args.overlay,
        overrides=overrides,
        data_dir=args.data_dir,
        split=args.split,
        steps=args.steps,
        lr=args.lr,
        num_samples=args.num_samples,
        crop_size=args.crop_size,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
