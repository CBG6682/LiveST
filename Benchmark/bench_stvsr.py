"""Full STVSR benchmark: LiteST-K vs. Bicubic, optional RIFE+Bicubic, and published baselines."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import yaml
from torch import Tensor

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from Benchmark.baselines import (
    BicubicBaseline,
    RIFEBicubicBaseline,
    evaluate_baseline_predictor,
    load_published_baselines,
)
from LiveST.Utils.config import ExperimentConfig, load_config
from LiveST.Utils.visualize import plot_benchmark_pareto

try:
    from LiveST.Data.dataset import VideoEvalDataset
    from LiveST.Engine.evaluator import STVSREvaluator
    from LiveST.Models.litest_k import build_litest_k

    _MODEL_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - depends on compiled CUDA wheels
    VideoEvalDataset = None  # type: ignore[assignment]
    STVSREvaluator = None  # type: ignore[assignment]
    build_litest_k = None  # type: ignore[assignment]
    _MODEL_IMPORT_ERROR = exc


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


def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _make_synthetic_dataset(
    num_samples: int,
    height: int = 256,
    width: int = 448,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build deterministic synthetic triplet samples for dry-run benchmarking."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    samples: list[dict[str, Any]] = []
    yy = torch.linspace(0.0, 1.0, height).view(1, height, 1)
    xx = torch.linspace(0.0, 1.0, width).view(1, 1, width)

    for idx in range(num_samples):
        shift = 0.05 * idx
        base = torch.cat(
            [
                0.5 + 0.4 * torch.sin(2.0 * np.pi * (xx * 3.0 + shift)),
                0.5 + 0.4 * torch.cos(2.0 * np.pi * (yy * 2.0 + shift)),
                0.5 + 0.3 * torch.sin(2.0 * np.pi * (xx + yy + shift)),
            ],
            dim=0,
        )
        noise = 0.02 * torch.randn((3, height, width), generator=gen)
        im1 = (base + noise).clamp(0.0, 1.0)
        im2 = torch.roll(im1, shifts=1, dims=2)
        im3 = torch.roll(im1, shifts=2, dims=2)
        samples.append(
            {
                "im1": (im1 * 255.0).round().to(torch.uint8),
                "im2": (im2 * 255.0).round().to(torch.uint8),
                "im3": (im3 * 255.0).round().to(torch.uint8),
                "t": 0.5,
                "sample_id": f"synth_{idx:03d}",
                "clip": "synth_clip",
            }
        )
    return samples


def _load_model_weights(model: torch.nn.Module, ckpt_path: str | Path, device: torch.device) -> None:
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    if path.is_dir():
        ema_file = path / "ema.safetensors"
        model_file = path / "model.safetensors"
        if ema_file.exists():
            path = ema_file
        elif model_file.exists():
            path = model_file
        else:
            raise FileNotFoundError(f"No model.safetensors or ema.safetensors found in {path}.")

    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device=str(device))
    else:
        state = torch.load(str(path), map_location=device, weights_only=True)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
    model.load_state_dict(state, strict=True)


def _measure_litest_k(
    cfg: ExperimentConfig,
    dataset: Sequence[dict[str, Any]] | Any,
    ckpt_path: str | Path | None,
    device: torch.device,
    max_samples: int | None,
    warmup: int,
    iters: int,
    run_label: str,
) -> dict[str, Any]:
    if build_litest_k is None or STVSREvaluator is None:
        return {
            "name": run_label,
            "category": "LiteST-K",
            "status": "SKIPPED",
            "error": f"LiteST-K dependencies unavailable: {_MODEL_IMPORT_ERROR}",
            "is_ours": True,
            "is_published": False,
        }

    model = build_litest_k(cfg.model).to(device=device)
    if ckpt_path is not None:
        _load_model_weights(model, ckpt_path, device=device)
    model.eval()
    params_m = float(sum(p.numel() for p in model.parameters()) / 1e6)

    evaluator = STVSREvaluator(model_cfg=cfg.model, eval_cfg=cfg.eval, device=device)
    metrics = evaluator.evaluate(
        model,
        dataset,
        max_samples=max_samples,
        collect_vis=False,
        compute_tof=cfg.eval.compute_tof,
    )

    # Measure inference latency on the first sample with warmup & CUDA sync.
    probe_sample = dataset[0]
    for _ in range(max(0, warmup)):
        _ = evaluator.predict_sample(model, probe_sample)
    _sync(device)

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    times_ms: list[float] = []
    for _ in range(max(1, iters)):
        _sync(device)
        t0 = time.perf_counter()
        _ = evaluator.predict_sample(model, probe_sample)
        _sync(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if device.type == "cuda" and torch.cuda.is_available()
        else 0.0
    )

    arr_ms = np.asarray(times_ms, dtype=np.float64)
    median_ms = float(np.median(arr_ms))
    p95_ms = float(np.percentile(arr_ms, 95))
    fps = float(1000.0 / median_ms) if median_ms > 0.0 else 0.0

    row: dict[str, Any] = {
        "name": run_label,
        "category": f"LiteST-K (Track {cfg.model.track})",
        "params_m": round(params_m, 3),
        "num_samples": int(metrics.get("num_samples", len(dataset))),
        "psnr_center": float(metrics.get("psnr_center", 0.0)),
        "ssim_center": float(metrics.get("ssim_center", 0.0)),
        "psnr_endpoints": float(metrics.get("psnr_endpoints", 0.0)),
        "ssim_endpoints": float(metrics.get("ssim_endpoints", 0.0)),
        "latency_median_ms": median_ms,
        "latency_p95_ms": p95_ms,
        "fps": fps,
        "peak_vram_mb": peak_vram_mb,
        "status": "OK",
        "is_ours": True,
        "is_published": False,
    }
    lpips_val = metrics.get("lpips", metrics.get("lpips_center"))
    if lpips_val is not None:
        row["lpips"] = float(lpips_val)
    if "tof" in metrics:
        row["tof"] = float(metrics["tof"])
    return row


def _fmt_num(val: Any, digits: int = 2) -> str:
    if val is None or val == "":
        return "--"
    try:
        return f"{float(val):.{digits}f}"
    except (TypeError, ValueError):
        return str(val)


def _export_csv(rows: Sequence[dict[str, Any]], out_path: Path) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _export_latex(rows: Sequence[dict[str, Any]], out_path: Path, caption: str) -> None:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Method & Params (M) & Center PSNR (dB) & Center SSIM & Latency (ms) & FPS & Peak VRAM (MB) \\\\",
        "\\midrule",
    ]
    for r in rows:
        name = str(r.get("name", "")).replace("_", "\\_")
        psnr = r.get("psnr_center", r.get("vid4_psnr_center"))
        ssim = r.get("ssim_center", r.get("vid4_ssim_center"))
        lines.append(
            f"{name} & {_fmt_num(r.get('params_m'), 2)} & {_fmt_num(psnr, 2)} & "
            f"{_fmt_num(ssim, 4)} & {_fmt_num(r.get('latency_median_ms'), 2)} & "
            f"{_fmt_num(r.get('fps'), 1)} & {_fmt_num(r.get('peak_vram_mb'), 1)} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _resolve_eval_split(data_dir: str | Path, split: str | None) -> str | None:
    """Return explicit `split` if provided; else auto-detect `'val'`/`'test'` when root has no parquet shards."""
    if split is not None:
        return split
    root = Path(data_dir)
    if any(root.glob("*.parquet")):
        return None
    for cand in ("val", "test"):
        cand_dir = root / cand
        if cand_dir.is_dir() and any(cand_dir.glob("*.parquet")):
            return cand
    return None


def run_full_benchmark(
    cfg: ExperimentConfig,
    out_dir: str | Path = "Assets",
    dataset: Sequence[dict[str, Any]] | Any | None = None,
    data_dir: str | Path | None = None,
    split: str | None = None,
    ckpt_path: str | Path | None = None,
    hf_ckpt_rel: str | None = None,
    max_samples: int | None = None,
    warmup: int | None = None,
    iters: int | None = None,
    device: torch.device | str | None = None,
    rife_fn: Callable[[Tensor, Tensor, float], Tensor] | None = None,
    include_published: bool = True,
    synthetic_samples: int = 4,
    synthetic_hw: tuple[int, int] = (256, 448),
) -> dict[str, Any]:
    """Run complete STVSR benchmark and export CSV, LaTeX, JSON, and Pareto charts."""
    dev = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    eff_warmup = int(cfg.eval.bench_warmup if warmup is None else warmup)
    eff_iters = int(cfg.eval.bench_iters if iters is None else iters)

    data_source = "provided"
    if dataset is None:
        if data_dir is not None and VideoEvalDataset is not None and Path(data_dir).exists():
            resolved_split = _resolve_eval_split(data_dir, split)
            dataset = VideoEvalDataset(data_dir, split=resolved_split)
            data_source = str(data_dir)
        else:
            dataset = _make_synthetic_dataset(
                num_samples=synthetic_samples,
                height=synthetic_hw[0],
                width=synthetic_hw[1],
                seed=cfg.train.seed,
            )
            data_source = f"synthetic_{synthetic_samples}x{synthetic_hw[0]}x{synthetic_hw[1]}"

    resolved_ckpt: str | Path | None = ckpt_path
    if hf_ckpt_rel and cfg.hf.enabled:
        target = Path(ckpt_path) if ckpt_path is not None else Path(out_dir) / "_hf_ckpt"
        if not target.exists():
            dest_dir = target if target.suffix == "" else target.parent
            from LiveST.Utils.hf_sync import HFStorageManager

            hf = HFStorageManager(cfg.hf)
            hf.download_folder(_strip_hf_prefix(hf_ckpt_rel, cfg.hf.prefix), dest_dir)
            resolved_ckpt = target if target.exists() else dest_dir

    rows: list[dict[str, Any]] = []

    # 1. LiteST-K model.
    run_label = f"LiteST-K-{cfg.model.model_size.capitalize()}-{cfg.model.track}"
    rows.append(
        _measure_litest_k(
            cfg=cfg,
            dataset=dataset,
            ckpt_path=resolved_ckpt,
            device=dev,
            max_samples=max_samples,
            warmup=eff_warmup,
            iters=eff_iters,
            run_label=run_label,
        )
    )

    # 2. Bicubic baseline.
    bicubic = BicubicBaseline(track=cfg.model.track, device=dev)
    rows.append(
        evaluate_baseline_predictor(
            name=bicubic.name,
            predictor=bicubic,
            dataset=dataset,
            crop_border=cfg.eval.crop_border,
            use_y_channel=cfg.eval.use_y_channel,
            compute_lpips=cfg.eval.compute_lpips,
            compute_tof=cfg.eval.compute_tof,
            max_samples=max_samples,
            device=dev,
            warmup=min(eff_warmup, 5),
            iters=min(eff_iters, 20),
            params_m=0.0,
        )
    )

    # 3. Optional RIFE + Bicubic baseline.
    if rife_fn is not None:
        rife_baseline = RIFEBicubicBaseline(interpolate_fn=rife_fn, track=cfg.model.track, device=dev)
        rows.append(
            evaluate_baseline_predictor(
                name=rife_baseline.name,
                predictor=rife_baseline,
                dataset=dataset,
                crop_border=cfg.eval.crop_border,
                use_y_channel=cfg.eval.use_y_channel,
                compute_lpips=cfg.eval.compute_lpips,
                compute_tof=cfg.eval.compute_tof,
                max_samples=max_samples,
                device=dev,
                warmup=min(eff_warmup, 5),
                iters=min(eff_iters, 20),
                params_m=None,
            )
        )

    # 4. Published protocol reference rows.
    if include_published:
        rows.extend(load_published_baselines(track=cfg.model.track))

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    csv_path = dest / "stvsr_benchmark.csv"
    tex_path = dest / "stvsr_benchmark.tex"
    json_path = dest / "stvsr_benchmark.json"
    pareto_latency_path = dest / "stvsr_pareto_latency.png"
    pareto_params_path = dest / "stvsr_pareto_params.png"

    _export_csv(rows, csv_path)
    _export_latex(rows, tex_path, caption=f"STVSR Benchmark Summary (Track {cfg.model.track})")

    measured = [
        r for r in rows if not r.get("is_published", False) and r.get("psnr_center") is not None
    ]
    if any("latency_median_ms" in r for r in measured):
        plot_benchmark_pareto(
            measured,
            out_path=pareto_latency_path,
            x_key="latency_median_ms",
            y_key="psnr_center",
            xlabel="Median Latency (ms, lower is better)",
            ylabel="Center PSNR (dB, higher is better)",
            title=f"STVSR Pareto: Center PSNR vs. Latency (Track {cfg.model.track})",
        )
    if any(r.get("params_m") is not None for r in measured):
        plot_benchmark_pareto(
            [r for r in measured if r.get("params_m") is not None],
            out_path=pareto_params_path,
            x_key="params_m",
            y_key="psnr_center",
            xlabel="Parameters (M, lower is better)",
            ylabel="Center PSNR (dB, higher is better)",
            title=f"STVSR Pareto: Center PSNR vs. Parameters (Track {cfg.model.track})",
        )

    report: dict[str, Any] = {
        "track": cfg.model.track,
        "model_size": cfg.model.model_size,
        "device": str(dev),
        "data_source": data_source,
        "warmup": eff_warmup,
        "iters": eff_iters,
        "results": rows,
        "csv_path": str(csv_path),
        "tex_path": str(tex_path),
        "json_path": str(json_path),
        "pareto_latency_path": str(pareto_latency_path),
        "pareto_params_path": str(pareto_params_path),
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full STVSR benchmark and export tables/plots.")
    parser.add_argument("--config", type=str, default="Configs/base_track_a.yaml", help="Base YAML config.")
    parser.add_argument("--overlay", type=str, action="append", default=None, help="Overlay YAML config(s).")
    parser.add_argument("--set", dest="overrides", type=str, action="append", default=None, help="Nested key=val override.")
    parser.add_argument("--ckpt", type=str, default=None, help="Optional checkpoint dir or .safetensors/.pt file.")
    parser.add_argument(
        "--hf-ckpt-rel",
        type=str,
        default=None,
        help="Optional HF Hub relative checkpoint folder to download if --ckpt is missing locally.",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Optional processed parquet dataset directory.")
    parser.add_argument("--split", type=str, default=None, help="Optional dataset split subdir (e.g. val, test).")
    parser.add_argument("--out-dir", type=str, default="Assets", help="Directory for CSV/LaTeX/JSON/PNG outputs.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on evaluation samples.")
    parser.add_argument("--warmup", type=int, default=None, help="Override warmup iterations.")
    parser.add_argument("--iters", type=int, default=None, help="Override timed iterations.")
    parser.add_argument("--device", type=str, default=None, help="Target device (e.g. cuda, cpu).")
    parser.add_argument("--no-published", action="store_true", help="Exclude published reference rows.")
    parser.add_argument("--synthetic-samples", type=int, default=4, help="Synthetic sample count if --data-dir omitted.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config, overlay_paths=args.overlay, overrides=_parse_overrides(args.overrides))
    report = run_full_benchmark(
        cfg=cfg,
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        split=args.split,
        ckpt_path=args.ckpt,
        hf_ckpt_rel=args.hf_ckpt_rel,
        max_samples=args.max_samples,
        warmup=args.warmup,
        iters=args.iters,
        device=args.device,
        include_published=not args.no_published,
        synthetic_samples=args.synthetic_samples,
    )
    print(f"[STVSR Benchmark] Track={report['track']} | Device={report['device']} | Data={report['data_source']}")
    for row in report["results"]:
        if row.get("is_published"):
            print(f"  - [Ref] {row['name']}: params={row.get('params_m')}M")
        elif row.get("status") == "SKIPPED":
            print(f"  - [SKIP] {row['name']}: {row.get('error')}")
        else:
            print(
                f"  - {row['name']}: PSNR={_fmt_num(row.get('psnr_center'))} dB | "
                f"SSIM={_fmt_num(row.get('ssim_center'), 4)} | "
                f"lat={_fmt_num(row.get('latency_median_ms'))} ms | "
                f"VRAM={_fmt_num(row.get('peak_vram_mb'), 1)} MB"
            )
    print(f"[STVSR Benchmark] Saved: {report['csv_path']} | {report['tex_path']} | {report['json_path']}")


if __name__ == "__main__":
    main()
