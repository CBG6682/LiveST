"""Gate G1 benchmark: VarlenSelfAttention1D vs. VisionDeltaBlock (unidir / bidir)."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from LiveST.Utils.visualize import plot_decoder_mixer_benchmark

try:
    from LiveST.Modules.decoder import VarlenDecoderMixer
    from vision_deltanet import VisionScanCache

    _MIXER_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - depends on compiled CUDA wheels
    VarlenDecoderMixer = None  # type: ignore[assignment]
    VisionScanCache = None  # type: ignore[assignment]
    _MIXER_IMPORT_ERROR = exc


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _clear_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _measure_single_mixer(
    mixer_type: str,
    grid_h: int,
    grid_w: int,
    dim: int,
    batch_size: int,
    warmup: int,
    iters: int,
    device: torch.device,
    dtype: torch.dtype,
    layer_idx: int = 0,
) -> dict[str, Any]:
    """Benchmark forward and forward+backward latency and peak VRAM for one mixer config."""
    name = f"{mixer_type}_{grid_h}x{grid_w}_c{dim}"
    seq_len = grid_h * grid_w
    total_tokens = batch_size * seq_len

    base_entry: dict[str, Any] = {
        "name": name,
        "mixer": mixer_type,
        "grid_h": grid_h,
        "grid_w": grid_w,
        "dim": dim,
        "batch_size": batch_size,
        "tokens_per_sample": seq_len,
        "total_tokens": total_tokens,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "status": "OK",
        "oom": False,
        "error": "",
    }

    if VarlenDecoderMixer is None:
        base_entry["status"] = "SKIPPED"
        base_entry["error"] = f"Mixer dependencies unavailable: {_MIXER_IMPORT_ERROR}"
        return base_entry

    if mixer_type == "attn" and dim % 64 != 0:
        base_entry["status"] = "UNSUPPORTED"
        base_entry["error"] = f"VarlenSelfAttention1D requires dim % 64 == 0, got dim={dim}."
        return base_entry

    _clear_memory(device)
    mixer: Any = None
    x: Tensor | None = None
    fwd_scan_cache: Any = None
    bwd_scan_cache: Any = None

    try:
        mixer = VarlenDecoderMixer(dim=dim, mixer_type=mixer_type, layer_idx=layer_idx).to(
            device=device
        )
        cu_seqlens = torch.arange(0, batch_size + 1, device=device, dtype=torch.int32) * seq_len
        grid_hw = torch.tensor([[grid_h, grid_w]] * batch_size, device=device, dtype=torch.int32)
        x = torch.randn(total_tokens, dim, device=device, dtype=dtype)
        use_cache = VisionScanCache is not None and mixer_type != "attn"
        fwd_scan_cache = VisionScanCache() if use_cache else None
        bwd_scan_cache = VisionScanCache() if use_cache else None
        amp_enabled = device.type == "cuda" and dtype == torch.float16

        # Forward latency & peak VRAM.
        mixer.eval()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype, enabled=amp_enabled):
            for _ in range(max(0, warmup)):
                _ = mixer(x, cu_seqlens=cu_seqlens, grid_hw=grid_hw, max_seqlen=seq_len, scan_cache=fwd_scan_cache)
            _sync(device)

            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)

            fwd_times: list[float] = []
            for _ in range(max(1, iters)):
                _sync(device)
                t0 = time.perf_counter()
                _ = mixer(x, cu_seqlens=cu_seqlens, grid_hw=grid_hw, max_seqlen=seq_len, scan_cache=fwd_scan_cache)
                _sync(device)
                fwd_times.append((time.perf_counter() - t0) * 1000.0)

        fwd_peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
            if device.type == "cuda" and torch.cuda.is_available()
            else 0.0
        )

        # Forward + backward latency & peak VRAM.
        mixer.train()
        x_bwd = x.detach().clone().requires_grad_(True)
        for _ in range(max(0, warmup)):
            mixer.zero_grad(set_to_none=True)
            if x_bwd.grad is not None:
                x_bwd.grad = None
            with torch.amp.autocast("cuda", dtype=dtype, enabled=amp_enabled):
                out = mixer(x_bwd, cu_seqlens=cu_seqlens, grid_hw=grid_hw, max_seqlen=seq_len, scan_cache=bwd_scan_cache)
                loss = out.float().square().mean()
            loss.backward()
        _sync(device)

        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        fwdbwd_times: list[float] = []
        for _ in range(max(1, iters)):
            mixer.zero_grad(set_to_none=True)
            if x_bwd.grad is not None:
                x_bwd.grad = None
            _sync(device)
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=dtype, enabled=amp_enabled):
                out = mixer(x_bwd, cu_seqlens=cu_seqlens, grid_hw=grid_hw, max_seqlen=seq_len, scan_cache=bwd_scan_cache)
                loss = out.float().square().mean()
            loss.backward()
            _sync(device)
            fwdbwd_times.append((time.perf_counter() - t0) * 1000.0)

        fwdbwd_peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
            if device.type == "cuda" and torch.cuda.is_available()
            else 0.0
        )

        fwd_arr = np.asarray(fwd_times, dtype=np.float64)
        fb_arr = np.asarray(fwdbwd_times, dtype=np.float64)
        params = int(sum(p.numel() for p in mixer.parameters()))

        base_entry.update(
            {
                "params": params,
                "fwd_median_ms": float(np.median(fwd_arr)),
                "fwd_p95_ms": float(np.percentile(fwd_arr, 95)),
                "fwdbwd_median_ms": float(np.median(fb_arr)),
                "fwdbwd_p95_ms": float(np.percentile(fb_arr, 95)),
                "latency_median_ms": float(np.median(fb_arr)),
                "fwd_peak_vram_mb": fwd_peak_vram_mb,
                "fwdbwd_peak_vram_mb": fwdbwd_peak_vram_mb,
                "peak_vram_mb": max(fwd_peak_vram_mb, fwdbwd_peak_vram_mb),
            }
        )
    except BaseException as exc:
        if _is_oom_error(exc):
            base_entry.update(
                {
                    "status": "OOM",
                    "oom": True,
                    "error": str(exc),
                    "verdict": "OOM -> GDN wins by default",
                    "fwd_median_ms": None,
                    "fwd_p95_ms": None,
                    "fwdbwd_median_ms": None,
                    "fwdbwd_p95_ms": None,
                    "latency_median_ms": None,
                    "fwd_peak_vram_mb": None,
                    "fwdbwd_peak_vram_mb": None,
                    "peak_vram_mb": None,
                }
            )
        else:
            raise
    finally:
        del mixer, x, fwd_scan_cache, bwd_scan_cache
        _clear_memory(device)

    return base_entry


def _write_csv(rows: Sequence[dict[str, Any]], out_path: Path) -> None:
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


def benchmark_decoder_mixers(
    out_dir: str | Path = "Assets",
    batch_size: int = 3,
    warmup: int = 20,
    iters: int = 100,
    device: torch.device | str | None = None,
    configs: Sequence[tuple[int, int, int, tuple[str, ...]]] | None = None,
) -> dict[str, Any]:
    """Run Gate G1 comparison across grids and channels.

    Default grid matrix:
      - ``90x160`` at ``C=64``: 1:1 comparison across ``attn``, ``gdn_unidir``, ``gdn_bidir``.
      - ``180x320`` at ``C=64``: 1:1 comparison across ``attn``, ``gdn_unidir``, ``gdn_bidir``.
      - ``180x320`` at ``C=48``: GDN-only (Attention requires ``C % 64 == 0``).
    """
    dev = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    dtype = torch.float16 if dev.type == "cuda" else torch.float32

    matrix = configs or (
        (90, 160, 64, ("attn", "gdn_unidir", "gdn_bidir")),
        (180, 320, 64, ("attn", "gdn_unidir", "gdn_bidir")),
        (180, 320, 48, ("gdn_unidir", "gdn_bidir")),
    )

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for grid_h, grid_w, dim, mixers in matrix:
        for mixer_type in mixers:
            row = _measure_single_mixer(
                mixer_type=mixer_type,
                grid_h=grid_h,
                grid_w=grid_w,
                dim=dim,
                batch_size=batch_size,
                warmup=warmup,
                iters=iters,
                device=dev,
                dtype=dtype,
            )
            results.append(row)

    attn_oom = any(r.get("mixer") == "attn" and r.get("oom") for r in results)
    summary_verdict = (
        "Attention hit OOM on at least one target grid -> GDN wins by default."
        if attn_oom
        else "All requested mixers completed without OOM; compare median latency and peak VRAM."
    )

    report: dict[str, Any] = {
        "gate": "G1",
        "device": str(dev),
        "dtype": str(dtype).replace("torch.", ""),
        "batch_size": batch_size,
        "warmup": warmup,
        "iters": iters,
        "verdict": summary_verdict,
        "results": results,
    }

    json_path = dest / "gate_g1_decoder_mixer.json"
    csv_path = dest / "gate_g1_decoder_mixer.csv"
    plot_path = dest / "gate_g1_decoder_mixer.png"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    _write_csv(results, csv_path)

    plottable = [r for r in results if r.get("status") == "OK" and r.get("latency_median_ms") is not None]
    if plottable:
        plot_decoder_mixer_benchmark(
            plottable,
            out_path=plot_path,
            title="Gate G1: Decoder Mixer (Fwd+Bwd Latency & Peak VRAM)",
        )
        report["plot_path"] = str(plot_path)
    report["json_path"] = str(json_path)
    report["csv_path"] = str(csv_path)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate G1: Decoder mixer benchmark (GDN vs Attention).")
    parser.add_argument("--out-dir", type=str, default="Assets", help="Directory for JSON/CSV/PNG outputs.")
    parser.add_argument("--batch-size", type=int, default=3, help="Packed frame count (default: 3 for 3B decoder).")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup iterations per config.")
    parser.add_argument("--iters", type=int, default=100, help="Timed iterations per config.")
    parser.add_argument("--device", type=str, default=None, help="Target device (e.g. cuda, cpu).")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = benchmark_decoder_mixers(
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        warmup=args.warmup,
        iters=args.iters,
        device=args.device,
    )
    print(f"[Gate G1] Verdict: {report['verdict']}")
    for row in report["results"]:
        if row["status"] == "OK":
            print(
                f"  - {row['name']}: fwd={row['fwd_median_ms']:.2f}ms, "
                f"fwd+bwd={row['fwdbwd_median_ms']:.2f}ms, "
                f"peak_vram={row['peak_vram_mb']:.1f}MB"
            )
        else:
            print(f"  - {row['name']}: {row['status']} ({row.get('error', '')})")
    print(f"[Gate G1] Saved: {report['json_path']} | {report['csv_path']}")


if __name__ == "__main__":
    main()
