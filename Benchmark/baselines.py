"""STVSR baseline wrappers and published protocol reference metadata."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from LiveST.Utils.metrics import LPIPSMetric, compute_psnr, compute_ssim, compute_warping_error

_INDEPENDENT_TRIPLET_CLIPS = {"vimeo90k_test", "vimeo_medium"}
_GENERIC_CLIP_NAMES = {"", "default", "gt", "hr", "truth", "original", "frames"}


def _resolve_clip_key(sample: dict[str, Any]) -> str:
    """Resolve a clip identifier, falling back to `sample_id` prefix for generic folder names."""
    clip_name = str(sample.get("clip_name", sample.get("clip", "")))
    if clip_name.lower() in _GENERIC_CLIP_NAMES:
        sample_id = str(sample.get("sample_id", ""))
        if "_" in sample_id:
            return sample_id.rsplit("_", 1)[0]
        return clip_name or "default"
    return clip_name


@dataclass(frozen=True)
class BaselineEntry:
    """Reference metadata for a published STVSR baseline.

    Published quality metrics default to ``None`` unless supplied from verified
    paper tables or measured locally.
    """

    name: str
    category: str
    params_m: float | None
    track: str = "A"
    vid4_psnr_center: float | None = None
    vid4_ssim_center: float | None = None
    vimeo_psnr_center: float | None = None
    vimeo_ssim_center: float | None = None
    source: str = ""
    is_published: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Parameter counts and protocol notes follow Docs/protocol.md.
# Leave PSNR/SSIM as None until verified directly against original papers.
PUBLISHED_BASELINES: tuple[BaselineEntry, ...] = (
    BaselineEntry(
        name="Zooming Slow-Mo",
        category="One-stage STVSR",
        params_m=11.1,
        track="A",
        source="CVPR 2020 (Docs/protocol.md)",
    ),
    BaselineEntry(
        name="TMNet",
        category="One-stage continuous",
        params_m=12.3,
        track="A",
        source="CVPR 2021 (Docs/protocol.md)",
    ),
    BaselineEntry(
        name="RSTT-S",
        category="One-stage Transformer",
        params_m=4.7,
        track="A",
        source="CVPR 2022 (Docs/protocol.md)",
    ),
    BaselineEntry(
        name="RSTT-L",
        category="One-stage Transformer",
        params_m=7.7,
        track="A",
        source="CVPR 2022 (Docs/protocol.md)",
    ),
    BaselineEntry(
        name="SAFA",
        category="One-stage adaptive",
        params_m=4.94,
        track="A",
        source="ICCV 2023 / arXiv:2310.17294 (Docs/protocol.md)",
    ),
    BaselineEntry(
        name="VideoINR",
        category="Continuous STVSR",
        params_m=11.3,
        track="A",
        source="CVPR 2022 / arXiv:2206.04647 (Docs/protocol.md)",
    ),
    BaselineEntry(
        name="MoTIF",
        category="Continuous STVSR",
        params_m=12.6,
        track="A",
        source="CVPR 2023 (Docs/protocol.md)",
    ),
    BaselineEntry(
        name="BF-STVSR",
        category="Continuous STVSR",
        params_m=13.5,
        track="A",
        source="arXiv:2501.11043 (Docs/protocol.md)",
    ),
)


def load_published_baselines(track: str = "A") -> list[dict[str, Any]]:
    """Return published baseline entries filtered by track (`A` or `B`)."""
    norm_track = track.upper()
    return [entry.to_dict() for entry in PUBLISHED_BASELINES if entry.track.upper() == norm_track]


def _to_chw_float(img: Tensor, device: torch.device) -> Tensor:
    """Convert `(3, H, W)` uint8 or float image tensor to FP32 in `[0, 1]` on `device`."""
    if img.ndim == 4 and img.shape[0] == 1:
        img = img.squeeze(0)
    if img.dtype == torch.uint8:
        out = img.to(device=device, dtype=torch.float32) / 255.0
    else:
        out = img.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    return out


class BicubicBaseline:
    """Zero-parameter spatial bicubic + linear temporal blend baseline."""

    def __init__(self, track: str = "A", device: torch.device | str = "cpu") -> None:
        norm_track = track.upper()
        if norm_track not in ("A", "B"):
            raise ValueError(f"Unsupported track={track!r}; expected 'A' or 'B'.")
        self.track = norm_track
        self.scale = 4 if self.track == "A" else 2
        self.device = torch.device(device)
        self.name = f"Bicubic+{self.scale}x"

    @torch.inference_mode()
    def __call__(self, sample: dict[str, Any]) -> tuple[Tensor, Tensor, Tensor]:
        """Predict `(pred_t, pred_mid, pred_t1)` as `(3, H, W)` FP32 CPU tensors."""
        gt_t = _to_chw_float(sample["im1"], self.device).unsqueeze(0)
        gt_t1 = _to_chw_float(sample["im3"], self.device).unsqueeze(0)
        t_val = float(sample.get("t", 0.5))

        h, w = int(gt_t.shape[-2]), int(gt_t.shape[-1])
        lr_h, lr_w = max(1, h // self.scale), max(1, w // self.scale)

        lr_t = F.interpolate(
            gt_t, size=(lr_h, lr_w), mode="bicubic", align_corners=False, antialias=True
        ).clamp(0.0, 1.0)
        lr_t1 = F.interpolate(
            gt_t1, size=(lr_h, lr_w), mode="bicubic", align_corners=False, antialias=True
        ).clamp(0.0, 1.0)

        pred_t = F.interpolate(
            lr_t, size=(h, w), mode="bicubic", align_corners=False, antialias=False
        ).clamp(0.0, 1.0)
        pred_t1 = F.interpolate(
            lr_t1, size=(h, w), mode="bicubic", align_corners=False, antialias=False
        ).clamp(0.0, 1.0)
        pred_mid = ((1.0 - t_val) * pred_t + t_val * pred_t1).clamp(0.0, 1.0)

        return (
            pred_t.squeeze(0).cpu(),
            pred_mid.squeeze(0).cpu(),
            pred_t1.squeeze(0).cpu(),
        )


class RIFEBicubicBaseline:
    """Two-stage baseline wrapper: external RIFE frame interpolation + bicubic upsampling."""

    def __init__(
        self,
        interpolate_fn: Callable[[Tensor, Tensor, float], Tensor] | None = None,
        track: str = "A",
        device: torch.device | str = "cpu",
    ) -> None:
        norm_track = track.upper()
        if norm_track not in ("A", "B"):
            raise ValueError(f"Unsupported track={track!r}; expected 'A' or 'B'.")
        self.track = norm_track
        self.scale = 4 if self.track == "A" else 2
        self.device = torch.device(device)
        self.interpolate_fn = interpolate_fn
        self.name = f"RIFE+Bicubic{self.scale}x"

    @property
    def available(self) -> bool:
        return self.interpolate_fn is not None

    @torch.inference_mode()
    def __call__(self, sample: dict[str, Any]) -> tuple[Tensor, Tensor, Tensor]:
        """Predict `(pred_t, pred_mid, pred_t1)` using RIFE on LR frames then bicubic SR."""
        if self.interpolate_fn is None:
            raise RuntimeError(
                "RIFEBicubicBaseline requires an external `interpolate_fn(lr_t, lr_t1, t) -> lr_mid`."
            )

        gt_t = _to_chw_float(sample["im1"], self.device).unsqueeze(0)
        gt_t1 = _to_chw_float(sample["im3"], self.device).unsqueeze(0)
        t_val = float(sample.get("t", 0.5))

        h, w = int(gt_t.shape[-2]), int(gt_t.shape[-1])
        lr_h, lr_w = max(1, h // self.scale), max(1, w // self.scale)

        lr_t = F.interpolate(
            gt_t, size=(lr_h, lr_w), mode="bicubic", align_corners=False, antialias=True
        ).clamp(0.0, 1.0)
        lr_t1 = F.interpolate(
            gt_t1, size=(lr_h, lr_w), mode="bicubic", align_corners=False, antialias=True
        ).clamp(0.0, 1.0)

        lr_mid = self.interpolate_fn(lr_t.squeeze(0), lr_t1.squeeze(0), t_val)
        if lr_mid.ndim == 3:
            lr_mid = lr_mid.unsqueeze(0)
        lr_mid = lr_mid.to(device=self.device, dtype=torch.float32).clamp(0.0, 1.0)

        pred_t = F.interpolate(
            lr_t, size=(h, w), mode="bicubic", align_corners=False, antialias=False
        ).clamp(0.0, 1.0)
        pred_mid = F.interpolate(
            lr_mid, size=(h, w), mode="bicubic", align_corners=False, antialias=False
        ).clamp(0.0, 1.0)
        pred_t1 = F.interpolate(
            lr_t1, size=(h, w), mode="bicubic", align_corners=False, antialias=False
        ).clamp(0.0, 1.0)

        return (
            pred_t.squeeze(0).cpu(),
            pred_mid.squeeze(0).cpu(),
            pred_t1.squeeze(0).cpu(),
        )


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def evaluate_baseline_predictor(
    name: str,
    predictor: Callable[[dict[str, Any]], tuple[Tensor, Tensor, Tensor]],
    dataset: Sequence[dict[str, Any]] | Any,
    crop_border: int = 4,
    use_y_channel: bool = True,
    compute_lpips: bool = False,
    compute_tof: bool = False,
    max_samples: int | None = None,
    device: torch.device | str = "cpu",
    warmup: int = 5,
    iters: int = 20,
    params_m: float | None = 0.0,
) -> dict[str, Any]:
    """Measure quality metrics, latency (median/p95), FPS, and peak VRAM for a predictor."""
    dev = torch.device(device)
    n_total = len(dataset) if max_samples is None else min(len(dataset), int(max_samples))
    if n_total <= 0:
        raise ValueError("Dataset must contain at least one sample for baseline evaluation.")

    lpips_metric: LPIPSMetric | None = None
    if compute_lpips:
        try:
            lpips_metric = LPIPSMetric(net="alex", device=dev)
        except ImportError:
            lpips_metric = None

    psnr_center: list[float] = []
    ssim_center: list[float] = []
    psnr_end: list[float] = []
    ssim_end: list[float] = []
    lpips_scores: list[float] = []
    prev_pair: dict[str, tuple[Tensor, Tensor]] = {}
    tof_sum: dict[str, float] = {}
    tof_cnt: dict[str, int] = {}

    for idx in range(n_total):
        sample = dataset[idx]
        pred_t, pred_mid, pred_t1 = predictor(sample)

        gt_t = _to_chw_float(sample["im1"], torch.device("cpu"))
        gt_mid = _to_chw_float(sample["im2"], torch.device("cpu"))
        gt_t1 = _to_chw_float(sample["im3"], torch.device("cpu"))

        psnr_center.append(compute_psnr(pred_mid, gt_mid, crop_border=crop_border, use_y_channel=use_y_channel))
        ssim_center.append(compute_ssim(pred_mid, gt_mid, crop_border=crop_border, use_y_channel=use_y_channel))
        psnr_end.append(
            0.5
            * (
                compute_psnr(pred_t, gt_t, crop_border=crop_border, use_y_channel=use_y_channel)
                + compute_psnr(pred_t1, gt_t1, crop_border=crop_border, use_y_channel=use_y_channel)
            )
        )
        ssim_end.append(
            0.5
            * (
                compute_ssim(pred_t, gt_t, crop_border=crop_border, use_y_channel=use_y_channel)
                + compute_ssim(pred_t1, gt_t1, crop_border=crop_border, use_y_channel=use_y_channel)
            )
        )

        if lpips_metric is not None:
            lpips_scores.append(lpips_metric(pred_mid, gt_mid, crop_border=crop_border))

        if compute_tof:
            clip_id = _resolve_clip_key(sample)
            if clip_id in _INDEPENDENT_TRIPLET_CLIPS:
                err = compute_warping_error([pred_t, pred_mid, pred_t1], [gt_t, gt_mid, gt_t1])
            else:
                prev = prev_pair.get(clip_id)
                if (
                    prev is not None
                    and prev[0].shape == pred_mid.shape
                    and prev[1].shape == gt_mid.shape
                    and prev[0].shape == prev[1].shape
                ):
                    prev_pred, prev_gt = prev
                    err = compute_warping_error(
                        [prev_pred, pred_mid, pred_t1],
                        [prev_gt, gt_mid, gt_t1],
                    )
                else:
                    err = compute_warping_error([pred_t, pred_mid, pred_t1], [gt_t, gt_mid, gt_t1])
                prev_pair[clip_id] = (pred_t1, gt_t1)
            tof_sum[clip_id] = tof_sum.get(clip_id, 0.0) + 2.0 * err
            tof_cnt[clip_id] = tof_cnt.get(clip_id, 0) + 2

    # Measure inference latency on the first sample with proper warmup and CUDA sync.
    probe_sample = dataset[0]
    for _ in range(max(0, warmup)):
        _ = predictor(probe_sample)
    _sync_if_cuda(dev)

    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)

    times_ms: list[float] = []
    for _ in range(max(1, iters)):
        _sync_if_cuda(dev)
        t0 = time.perf_counter()
        _ = predictor(probe_sample)
        _sync_if_cuda(dev)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))
        if dev.type == "cuda" and torch.cuda.is_available()
        else 0.0
    )

    arr_ms = np.asarray(times_ms, dtype=np.float64)
    median_ms = float(np.median(arr_ms))
    p95_ms = float(np.percentile(arr_ms, 95))
    fps = float(1000.0 / median_ms) if median_ms > 0.0 else 0.0

    tof_vals: list[float] = []
    if compute_tof and tof_cnt:
        for clip_id in sorted(tof_cnt.keys()):
            if tof_cnt[clip_id] > 0:
                tof_vals.append(tof_sum[clip_id] / float(tof_cnt[clip_id]))

    result: dict[str, Any] = {
        "name": name,
        "category": "Measured baseline",
        "params_m": params_m,
        "num_samples": n_total,
        "psnr_center": float(np.mean(psnr_center)),
        "ssim_center": float(np.mean(ssim_center)),
        "psnr_endpoints": float(np.mean(psnr_end)),
        "ssim_endpoints": float(np.mean(ssim_end)),
        "latency_median_ms": median_ms,
        "latency_p95_ms": p95_ms,
        "fps": fps,
        "peak_vram_mb": peak_vram_mb,
        "is_ours": False,
        "is_published": False,
    }
    if lpips_scores:
        result["lpips_center"] = float(np.mean(lpips_scores))
    if tof_vals:
        result["tof"] = float(np.mean(tof_vals))
    return result
