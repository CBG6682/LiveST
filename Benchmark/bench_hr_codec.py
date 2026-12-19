"""HR storage codec benchmark: WebP lossless vs. PNG vs. JPEG q95 / q98."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from LiveST.Utils.metrics import compute_psnr, compute_ssim

SUPPORTED_CODECS: tuple[str, ...] = ("webp_lossless", "png", "jpeg95", "jpeg98")
VIMEO_ESTIMATED_FRAMES = 25656 * 3


def _encode_image(img: Image.Image, codec: str) -> bytes:
    buf = io.BytesIO()
    if codec == "webp_lossless":
        img.save(buf, format="WEBP", lossless=True, quality=100, method=4)
    elif codec == "png":
        img.save(buf, format="PNG", compress_level=6)
    elif codec == "jpeg95":
        img.convert("RGB").save(buf, format="JPEG", quality=95, subsampling=0)
    elif codec == "jpeg98":
        img.convert("RGB").save(buf, format="JPEG", quality=98, subsampling=0)
    else:
        raise ValueError(f"Unsupported codec={codec!r}; expected one of {SUPPORTED_CODECS}.")
    return buf.getvalue()


def _decode_image(raw: bytes) -> Image.Image:
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB")


def _pil_to_chw_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.array(img, dtype=np.uint8, copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _generate_synthetic_images(num_samples: int, height: int = 256, width: int = 448, seed: int = 42) -> list[Image.Image]:
    """Generate deterministic multi-frequency natural-like test frames when no parquet dir is supplied."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = xx / max(1.0, width - 1.0)
    yn = yy / max(1.0, height - 1.0)

    images: list[Image.Image] = []
    for idx in range(num_samples):
        freq_x = 3.0 + (idx % 7) * 2.5
        freq_y = 2.0 + (idx % 5) * 3.0
        phase = idx * 0.37

        r = 0.5 + 0.35 * np.sin(2.0 * np.pi * freq_x * xn + phase) * np.cos(2.0 * np.pi * yn)
        g = 0.5 + 0.35 * np.cos(2.0 * np.pi * freq_y * yn + phase * 0.7) * (0.6 + 0.4 * xn)
        b = 0.5 + 0.3 * np.sin(2.0 * np.pi * (freq_x * xn + freq_y * yn) * 0.5)

        rgb = np.stack([r, g, b], axis=-1)
        # Overlay crisp geometric blocks to mimic high-frequency edges.
        x0 = int(rng.integers(0, max(1, width - 64)))
        y0 = int(rng.integers(0, max(1, height - 64)))
        rgb[y0 : y0 + 48, x0 : x0 + 48, :] = rng.uniform(0.0, 1.0, size=(3,))
        # Light sensor-like noise.
        rgb = np.clip(rgb + rng.normal(0.0, 0.015, size=rgb.shape), 0.0, 1.0)
        images.append(Image.fromarray((rgb * 255.0).round().astype(np.uint8), mode="RGB"))
    return images


def _load_images_from_dir(data_dir: str | Path, num_samples: int) -> list[Image.Image]:
    """Load up to `num_samples` images from PNG/JPG files or parquet shards in `data_dir`."""
    root = Path(data_dir)
    images: list[Image.Image] = []

    image_files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
    )
    for path in image_files:
        if len(images) >= num_samples:
            break
        with Image.open(path) as im:
            images.append(im.convert("RGB"))

    if len(images) >= num_samples:
        return images[:num_samples]

    parquet_files = sorted(root.rglob("*.parquet"))
    if parquet_files:
        import pyarrow.parquet as pq

        for pq_path in parquet_files:
            if len(images) >= num_samples:
                break
            table = pq.read_table(pq_path)
            cols = [c for c in ("im1", "im2", "im3") if c in table.column_names]
            if not cols:
                continue
            col_data = table.column(cols[0]).to_pylist()
            for item in col_data:
                if len(images) >= num_samples:
                    break
                raw = item.get("bytes") if isinstance(item, dict) else item
                if isinstance(raw, (bytes, bytearray)):
                    images.append(_decode_image(bytes(raw)))
    return images[:num_samples]


def _plot_codec_summary(results: Sequence[dict[str, Any]], out_path: Path) -> None:
    labels = [str(r["codec"]) for r in results]
    avg_kb = [float(r["avg_size_kb"]) for r in results]
    psnr_y = [float(r["psnr_y"]) for r in results]
    x = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    bars1 = ax1.bar(x, avg_kb, color="tab:purple", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_ylabel("Avg Size per Frame (KB)")
    ax1.set_title("HR Codec Size Comparison")
    ax1.grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars1, avg_kb):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val, f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    bars2 = ax2.bar(x, psnr_y, color="tab:cyan", alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha="right")
    ax2.set_ylabel("Y-PSNR (dB, capped at 100)")
    ax2.set_title("HR Codec Fidelity (Y Channel)")
    ax2.grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars2, psnr_y):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val, f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def benchmark_hr_codecs(
    out_dir: str | Path = "Assets",
    data_dir: str | Path | None = None,
    num_samples: int = 50,
    codecs: Sequence[str] = SUPPORTED_CODECS,
    height: int = 256,
    width: int = 448,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark compression ratio, encode/decode speed, and PSNR/SSIM across HR codecs."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    source = "synthetic"
    images: list[Image.Image] = []
    if data_dir is not None and Path(data_dir).exists():
        images = _load_images_from_dir(data_dir, num_samples=num_samples)
        if images:
            source = str(data_dir)
    if not images:
        images = _generate_synthetic_images(num_samples=num_samples, height=height, width=width, seed=seed)

    results: list[dict[str, Any]] = []
    raw_bytes_total = sum(im.size[0] * im.size[1] * 3 for im in images)

    for codec in codecs:
        sizes: list[int] = []
        psnr_y_vals: list[float] = []
        ssim_y_vals: list[float] = []
        psnr_rgb_vals: list[float] = []
        enc_ms_vals: list[float] = []
        dec_ms_vals: list[float] = []

        for im in images:
            ref_t = _pil_to_chw_tensor(im)

            t0 = time.perf_counter()
            raw = _encode_image(im, codec)
            enc_ms_vals.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            dec = _decode_image(raw)
            dec_ms_vals.append((time.perf_counter() - t1) * 1000.0)

            dec_t = _pil_to_chw_tensor(dec)
            sizes.append(len(raw))
            psnr_y_vals.append(compute_psnr(dec_t, ref_t, crop_border=0, use_y_channel=True))
            ssim_y_vals.append(compute_ssim(dec_t, ref_t, crop_border=0, use_y_channel=True))
            psnr_rgb_vals.append(compute_psnr(dec_t, ref_t, crop_border=0, use_y_channel=False))

        total_bytes = int(sum(sizes))
        avg_kb = float(np.mean(sizes) / 1024.0)
        est_vimeo_gb = float((avg_kb * VIMEO_ESTIMATED_FRAMES) / (1024.0 * 1024.0))
        ratio = float(raw_bytes_total / max(1, total_bytes))

        results.append(
            {
                "codec": codec,
                "num_samples": len(images),
                "avg_size_kb": round(avg_kb, 3),
                "compression_ratio": round(ratio, 3),
                "est_vimeo90k_gb": round(est_vimeo_gb, 3),
                "psnr_y": round(float(np.mean(psnr_y_vals)), 4),
                "ssim_y": round(float(np.mean(ssim_y_vals)), 6),
                "psnr_rgb": round(float(np.mean(psnr_rgb_vals)), 4),
                "encode_ms": round(float(np.median(enc_ms_vals)), 3),
                "decode_ms": round(float(np.median(dec_ms_vals)), 3),
            }
        )

    json_path = dest / "hr_codec_benchmark.json"
    csv_path = dest / "hr_codec_benchmark.csv"
    plot_path = dest / "hr_codec_benchmark.png"

    report: dict[str, Any] = {
        "source": source,
        "num_samples": len(images),
        "results": results,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "plot_path": str(plot_path),
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if results:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        _plot_codec_summary(results, plot_path)

    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark HR image codecs (WebP lossless, PNG, JPEG q95/q98).")
    parser.add_argument("--out-dir", type=str, default="Assets", help="Directory for output files.")
    parser.add_argument("--data-dir", type=str, default=None, help="Optional folder with images or parquet shards.")
    parser.add_argument("--num-samples", type=int, default=50, help="Number of frames to evaluate.")
    parser.add_argument("--height", type=int, default=256, help="Synthetic image height if --data-dir is absent.")
    parser.add_argument("--width", type=int, default=448, help="Synthetic image width if --data-dir is absent.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for synthetic image generation.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = benchmark_hr_codecs(
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        num_samples=args.num_samples,
        height=args.height,
        width=args.width,
        seed=args.seed,
    )
    print(f"[HR Codec] Source={report['source']} | Samples={report['num_samples']}")
    for row in report["results"]:
        print(
            f"  - {row['codec']:13s}: {row['avg_size_kb']:7.1f} KB/img | "
            f"est Vimeo={row['est_vimeo90k_gb']:.2f} GB | "
            f"Y-PSNR={row['psnr_y']:.2f} dB | SSIM={row['ssim_y']:.5f}"
        )
    print(f"[HR Codec] Saved: {report['json_path']} | {report['csv_path']}")


if __name__ == "__main__":
    main()
