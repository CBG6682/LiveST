"""Matplotlib visualization helpers for training curves, benchmarks, and qualitative cases."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor


def _ensure_parent(out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _tensor_to_hwc_np(img: Tensor) -> np.ndarray:
    """Convert `(3, H, W)` tensor in `[0, 1]` to `(H, W, 3)` float32 NumPy array."""
    x = img.detach().cpu().to(dtype=torch.float32)
    if x.ndim == 4 and x.shape[0] == 1:
        x = x.squeeze(0)
    if x.shape[0] == 1:
        x = x.expand(3, -1, -1)
    return np.clip(x.permute(1, 2, 0).numpy(), 0.0, 1.0)


def plot_training_curves(
    history: Sequence[dict[str, float]],
    out_path: str | Path,
    title: str = "LiteST-K Training Curves",
) -> Path:
    """Plot loss components and optional validation PSNR curve from trainer history."""
    dest = _ensure_parent(out_path)
    if not history:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No training logs available", ha="center", va="center")
        ax.set_title(title)
        fig.savefig(dest, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return dest

    steps = [h.get("step", i) for i, h in enumerate(history)]
    loss_keys = [
        k
        for k in (
            "loss_total",
            "loss_t",
            "loss_t1",
            "loss_mid",
            "loss_aux_lr",
            "loss_aux_enc",
            "loss_temp",
            "loss_edge",
            "loss_fft",
        )
        if any(k in h for h in history)
    ]
    has_val_psnr = any("val_psnr" in h for h in history)
    has_extra_val_psnr = any("extra_val_psnr" in h for h in history)
    has_psnr = has_val_psnr or has_extra_val_psnr

    ncols = 2 if has_psnr else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 4.5))
    ax_loss = axes[0] if has_psnr else axes

    for key in loss_keys:
        xs = [h.get("step", i) for i, h in enumerate(history) if key in h]
        ys = [h[key] for h in history if key in h]
        ax_loss.plot(xs, ys, label=key, linewidth=1.6)
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("Loss (FP32)")
    ax_loss.set_title(f"{title} — Loss")
    ax_loss.grid(True, alpha=0.3)
    if loss_keys:
        ax_loss.legend(fontsize=8)

    if has_psnr:
        ax_psnr = axes[1]
        if has_val_psnr:
            xs = [h.get("step", i) for i, h in enumerate(history) if "val_psnr" in h]
            ys = [h["val_psnr"] for h in history if "val_psnr" in h]
            ax_psnr.plot(xs, ys, marker="o", color="tab:green", linewidth=1.8, label="Val Center PSNR")
        if has_extra_val_psnr:
            xs_ext = [h.get("step", i) for i, h in enumerate(history) if "extra_val_psnr" in h]
            ys_ext = [h["extra_val_psnr"] for h in history if "extra_val_psnr" in h]
            ax_psnr.plot(
                xs_ext,
                ys_ext,
                marker="s",
                linestyle="--",
                color="tab:orange",
                linewidth=1.6,
                label="Extra Val Center PSNR",
            )
        ax_psnr.set_xlabel("Step")
        ax_psnr.set_ylabel("PSNR (dB)")
        ax_psnr.set_title(f"{title} — Validation PSNR")
        ax_psnr.grid(True, alpha=0.3)
        ax_psnr.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(dest, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return dest


def plot_decoder_mixer_benchmark(
    results: Sequence[dict[str, Any]],
    out_path: str | Path,
    title: str = "Gate G1: Decoder Mixer Comparison",
) -> Path:
    """Plot latency (ms) and peak VRAM (MB) bar charts comparing decoder mixers."""
    dest = _ensure_parent(out_path)
    labels = [str(r.get("name", r.get("mixer", f"m{i}"))) for i, r in enumerate(results)]
    latencies = [float(r.get("latency_median_ms", r.get("latency_ms", 0.0))) for r in results]
    vrams = [float(r.get("peak_vram_mb", 0.0)) for r in results]

    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    bars1 = ax1.bar(x, latencies, color="tab:blue", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.set_ylabel("Median Latency (ms)")
    ax1.set_title(f"{title} — Latency")
    ax1.grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars1, latencies):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val, f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    bars2 = ax2.bar(x, vrams, color="tab:orange", alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right")
    ax2.set_ylabel("Peak VRAM (MB)")
    ax2.set_title(f"{title} — Peak VRAM")
    ax2.grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars2, vrams):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val, f"{val:.0f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(dest, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return dest


def plot_benchmark_pareto(
    results: Sequence[dict[str, Any]],
    out_path: str | Path,
    x_key: str = "latency_median_ms",
    y_key: str = "psnr_center",
    xlabel: str = "Latency (ms, lower is better)",
    ylabel: str = "Center PSNR (dB, higher is better)",
    title: str = "STVSR Accuracy vs. Efficiency Pareto",
) -> Path:
    """Plot a scatter/Pareto comparison chart across STVSR methods."""
    dest = _ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(7.5, 5.0))

    for r in results:
        if x_key not in r or y_key not in r:
            continue
        x_val = float(r[x_key])
        y_val = float(r[y_key])
        name = str(r.get("name", "model"))
        is_ours = "litest" in name.lower() or bool(r.get("is_ours", False))
        ax.scatter(
            x_val,
            y_val,
            s=110 if is_ours else 70,
            color="tab:red" if is_ours else "tab:blue",
            marker="*" if is_ours else "o",
            zorder=4 if is_ours else 3,
        )
        ax.annotate(
            name,
            (x_val, y_val),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold" if is_ours else "normal",
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(dest, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return dest


def plot_success_failure_cases(
    records: Sequence[dict[str, Any]],
    out_path: str | Path,
    top_k: int = 4,
    title: str = "Qualitative Analysis: Success vs. High-Error Cases",
) -> Path:
    """Render `2 * top_k` rows x 4 columns: `[LR Bicubic | GT HR | Pred HR | |Pred - GT|]`.

    Records are sorted by `psnr` descending; the highest `top_k` form Success Cases
    and the lowest `top_k` form Failure / High-Error Cases.
    Each record dict must contain: `sample_id`, `psnr`, `ssim`, `lr_bicubic`, `gt`, `pred`.
    """
    dest = _ensure_parent(out_path)
    if not records:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No evaluation records available", ha="center", va="center")
        ax.set_title(title)
        fig.savefig(dest, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return dest

    sorted_recs = sorted(records, key=lambda r: float(r["psnr"]), reverse=True)
    k = max(1, min(int(top_k), len(sorted_recs)))
    success = sorted_recs[:k]
    failure = sorted_recs[-k:][::-1]
    selected = [(rec, "SUCCESS") for rec in success] + [(rec, "FAILURE") for rec in failure]

    nrows = len(selected)
    fig, axes = plt.subplots(nrows, 4, figsize=(16, 3.2 * nrows))
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["LR Input (bicubic)", "GT HR", "Predicted HR", "|Pred - GT| Heatmap"]
    for row_idx, (rec, tag) in enumerate(selected):
        lr_np = _tensor_to_hwc_np(rec["lr_bicubic"])
        gt_np = _tensor_to_hwc_np(rec["gt"])
        pred_np = _tensor_to_hwc_np(rec["pred"])
        err_map = np.mean(np.abs(pred_np - gt_np), axis=-1)

        sample_id = str(rec.get("sample_id", f"sample_{row_idx}"))
        psnr_val = float(rec["psnr"])
        ssim_val = float(rec["ssim"])

        axes[row_idx, 0].imshow(lr_np)
        axes[row_idx, 1].imshow(gt_np)
        axes[row_idx, 2].imshow(pred_np)
        im_err = axes[row_idx, 3].imshow(err_map, cmap="inferno", vmin=0.0, vmax=max(0.15, float(np.percentile(err_map, 99))))
        fig.colorbar(im_err, ax=axes[row_idx, 3], fraction=0.046, pad=0.02)

        tag_color = "tab:green" if tag == "SUCCESS" else "tab:red"
        axes[row_idx, 0].set_ylabel(
            f"[{tag}]\n{sample_id}\n{psnr_val:.2f} dB | {ssim_val:.4f}",
            fontsize=8.5,
            color=tag_color,
            fontweight="bold",
        )
        for col_idx in range(4):
            axes[row_idx, col_idx].set_xticks([])
            axes[row_idx, col_idx].set_yticks([])
            if row_idx == 0:
                axes[row_idx, col_idx].set_title(col_titles[col_idx], fontsize=10, fontweight="bold")

    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.005)
    fig.tight_layout()
    fig.savefig(dest, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return dest
