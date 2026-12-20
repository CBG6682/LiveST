"""Full-resolution batch=1 STVSR evaluator computing PSNR, SSIM, LPIPS, and tOF."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from varlen_convolution import varlen_patches_to_images

from LiveST.Data.collator import VarlenSTVSRCollator
from LiveST.Utils.config import EvalConfig, ModelConfig
from LiveST.Utils.metrics import LPIPSMetric, compute_psnr, compute_ssim, compute_warping_error

_INDEPENDENT_TRIPLET_CLIPS = {"vimeo90k_test", "vimeo_medium"}
_GENERIC_CLIP_NAMES = {"", "default", "gt", "hr", "truth", "original", "frames"}


def _resolve_clip_key(sample: dict[str, Any]) -> str:
    """Resolve a stable clip identifier, inferring a prefix from `sample_id` when `clip_name` is generic."""
    raw_name = sample.get("clip_name", "")
    clip_name = "" if raw_name is None else str(raw_name).strip()
    if clip_name.lower() in _GENERIC_CLIP_NAMES:
        sample_id = str(sample.get("sample_id", "")).strip()
        if "_" in sample_id:
            return sample_id.rsplit("_", 1)[0]
        return clip_name or "default"
    return clip_name


class STVSREvaluator:
    """Evaluate a LiteST-K model at full resolution (`batch=1`) with `@torch.inference_mode()`."""

    def __init__(
        self,
        model_cfg: ModelConfig,
        eval_cfg: EvalConfig,
        device: torch.device | str | None = None,
    ) -> None:
        self.model_cfg = model_cfg
        self.eval_cfg = eval_cfg
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.use_amp = self.device.type == "cuda"
        self.dtype = torch.float16 if self.use_amp else torch.float32
        self.collator = VarlenSTVSRCollator(
            track=model_cfg.track,
            patch_size=model_cfg.patch_size,
            dtype=self.dtype,
            include_gt=True,
            interp_kv_stride=model_cfg.interp_kv_stride,
        )
        self._lpips: LPIPSMetric | None = None

    def _get_lpips(self) -> LPIPSMetric | None:
        if not self.eval_cfg.compute_lpips:
            return None
        if self._lpips is None:
            try:
                self._lpips = LPIPSMetric(net="alex", device=self.device)
            except ImportError:
                return None
        return self._lpips

    @torch.inference_mode()
    def predict_sample(
        self,
        model: nn.Module,
        sample: dict[str, Any],
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run single-sample inference returning `(pred_t, pred_mid, pred_t1)` as `(3, H, W)` FP32."""
        was_training = model.training
        model.eval()

        batch = self.collator([sample]).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
            out = model(batch)

        p = self.model_cfg.patch_size
        pred_t = varlen_patches_to_images(
            out.pred_t.float(), out.cu_hr_b, out.hw_hr_b, patch_size=p, orig_hw=batch.orig_hr_hw
        )[0].clamp(0.0, 1.0)
        pred_mid = varlen_patches_to_images(
            out.pred_mid.float(), out.cu_hr_b, out.hw_hr_b, patch_size=p, orig_hw=batch.orig_hr_hw
        )[0].clamp(0.0, 1.0)
        pred_t1 = varlen_patches_to_images(
            out.pred_t1.float(), out.cu_hr_b, out.hw_hr_b, patch_size=p, orig_hw=batch.orig_hr_hw
        )[0].clamp(0.0, 1.0)

        if was_training:
            model.train()
        return pred_t.cpu(), pred_mid.cpu(), pred_t1.cpu()

    @torch.inference_mode()
    def evaluate(
        self,
        model: nn.Module,
        dataset: Sequence[dict[str, Any]] | Any,
        max_samples: int | None = None,
        collect_vis: bool = False,
        compute_tof: bool | None = None,
    ) -> dict[str, Any]:
        """Evaluate model across `dataset` and return aggregated metrics + optional vis records."""
        was_training = model.training
        model.eval()

        n_total = len(dataset) if max_samples is None else min(len(dataset), int(max_samples))
        use_y = bool(self.eval_cfg.use_y_channel)
        border = int(self.eval_cfg.crop_border)
        do_tof = bool(self.eval_cfg.compute_tof if compute_tof is None else compute_tof)
        lpips_metric = self._get_lpips()

        psnr_center: list[float] = []
        ssim_center: list[float] = []
        psnr_end: list[float] = []
        ssim_end: list[float] = []
        lpips_scores: list[float] = []
        vis_k = max(1, int(self.eval_cfg.vis_top_k))
        best_vis: list[dict[str, Any]] = []
        worst_vis: list[dict[str, Any]] = []
        prev_pair: dict[str, tuple[Tensor, Tensor]] = {}
        tof_sum: dict[str, float] = {}
        tof_cnt: dict[str, int] = {}

        for idx in range(n_total):
            sample = dataset[idx]
            pred_t, pred_mid, pred_t1 = self.predict_sample(model, sample)

            gt_t = sample["im1"].to(dtype=torch.float32) / (255.0 if sample["im1"].dtype == torch.uint8 else 1.0)
            gt_mid = sample["im2"].to(dtype=torch.float32) / (255.0 if sample["im2"].dtype == torch.uint8 else 1.0)
            gt_t1 = sample["im3"].to(dtype=torch.float32) / (255.0 if sample["im3"].dtype == torch.uint8 else 1.0)

            p_mid = compute_psnr(pred_mid, gt_mid, crop_border=border, use_y_channel=use_y)
            s_mid = compute_ssim(pred_mid, gt_mid, crop_border=border, use_y_channel=use_y)
            p_t = compute_psnr(pred_t, gt_t, crop_border=border, use_y_channel=use_y)
            p_t1 = compute_psnr(pred_t1, gt_t1, crop_border=border, use_y_channel=use_y)
            s_t = compute_ssim(pred_t, gt_t, crop_border=border, use_y_channel=use_y)
            s_t1 = compute_ssim(pred_t1, gt_t1, crop_border=border, use_y_channel=use_y)

            psnr_center.append(p_mid)
            ssim_center.append(s_mid)
            psnr_end.append(0.5 * (p_t + p_t1))
            ssim_end.append(0.5 * (s_t + s_t1))

            if lpips_metric is not None:
                lpips_scores.append(lpips_metric(pred_mid, gt_mid, crop_border=border))

            if do_tof:
                clip_name = _resolve_clip_key(sample)
                if clip_name in _INDEPENDENT_TRIPLET_CLIPS:
                    err = compute_warping_error(
                        [pred_t, pred_mid, pred_t1],
                        [gt_t, gt_mid, gt_t1],
                    )
                    tof_sum[clip_name] = tof_sum.get(clip_name, 0.0) + 2.0 * err
                    tof_cnt[clip_name] = tof_cnt.get(clip_name, 0) + 2
                else:
                    if clip_name not in prev_pair:
                        err = compute_warping_error(
                            [pred_t, pred_mid, pred_t1],
                            [gt_t, gt_mid, gt_t1],
                        )
                    else:
                        prev_pred, prev_gt = prev_pair[clip_name]
                        if prev_pred.shape == pred_mid.shape == prev_gt.shape == gt_mid.shape:
                            err = compute_warping_error(
                                [prev_pred, pred_mid, pred_t1],
                                [prev_gt, gt_mid, gt_t1],
                            )
                        else:
                            err = compute_warping_error(
                                [pred_t, pred_mid, pred_t1],
                                [gt_t, gt_mid, gt_t1],
                            )
                    prev_pair[clip_name] = (pred_t1, gt_t1)
                    tof_sum[clip_name] = tof_sum.get(clip_name, 0.0) + 2.0 * err
                    tof_cnt[clip_name] = tof_cnt.get(clip_name, 0) + 2

            if collect_vis:
                want_best = len(best_vis) < vis_k or p_mid > float(best_vis[-1]["psnr"])
                want_worst = len(worst_vis) < vis_k or p_mid < float(worst_vis[-1]["psnr"])
                if want_best or want_worst:
                    h_hr, w_hr = int(gt_mid.shape[1]), int(gt_mid.shape[2])
                    scale = 4 if self.model_cfg.track == "A" else 2
                    lr_mid = F.interpolate(
                        gt_mid.unsqueeze(0),
                        size=(h_hr // scale, w_hr // scale),
                        mode="bicubic",
                        align_corners=False,
                        antialias=True,
                    ).clamp(0.0, 1.0)
                    lr_bic = F.interpolate(
                        lr_mid,
                        size=(h_hr, w_hr),
                        mode="bicubic",
                        align_corners=False,
                        antialias=False,
                    ).squeeze(0).clamp(0.0, 1.0)
                    record: dict[str, Any] = {
                        "sample_id": str(sample.get("sample_id", f"s{idx:05d}")),
                        "psnr": p_mid,
                        "ssim": s_mid,
                        "lr_bicubic": lr_bic.cpu(),
                        "gt": gt_mid.cpu(),
                        "pred": pred_mid.cpu(),
                    }
                    if want_best:
                        best_vis.append(record)
                        best_vis.sort(key=lambda r: float(r["psnr"]), reverse=True)
                        del best_vis[vis_k:]
                    if want_worst:
                        worst_vis.append(record)
                        worst_vis.sort(key=lambda r: float(r["psnr"]))
                        del worst_vis[vis_k:]

        mean_tof = 0.0
        if do_tof and tof_sum:
            clip_tofs = [
                tof_sum[name] / tof_cnt[name]
                for name in tof_sum
                if tof_cnt[name] > 0
            ]
            mean_tof = float(sum(clip_tofs) / len(clip_tofs)) if clip_tofs else 0.0

        vis_records: list[dict[str, Any]] = []
        if collect_vis:
            seen_ids: set[str] = set()
            for rec in best_vis + worst_vis:
                sid = str(rec["sample_id"])
                if sid not in seen_ids:
                    seen_ids.add(sid)
                    vis_records.append(rec)

        metrics: dict[str, Any] = {
            "num_samples": n_total,
            "use_y_channel": use_y,
            "crop_border": border,
            "psnr_center": float(sum(psnr_center) / len(psnr_center)) if psnr_center else 0.0,
            "ssim_center": float(sum(ssim_center) / len(ssim_center)) if ssim_center else 0.0,
            "psnr_endpoints": float(sum(psnr_end) / len(psnr_end)) if psnr_end else 0.0,
            "ssim_endpoints": float(sum(ssim_end) / len(ssim_end)) if ssim_end else 0.0,
        }
        if lpips_scores:
            metrics["lpips"] = float(sum(lpips_scores) / len(lpips_scores))
        if do_tof:
            metrics["tof"] = mean_tof
        if collect_vis:
            metrics["vis_records"] = vis_records

        if was_training:
            model.train()
        return metrics
