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
        vis_records: list[dict[str, Any]] = []
        clip_preds: dict[str, list[Tensor]] = {}
        clip_gts: dict[str, list[Tensor]] = {}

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
                clip_name = str(sample.get("clip_name", "default"))
                if clip_name not in clip_preds:
                    clip_preds[clip_name] = [pred_t, pred_mid, pred_t1]
                    clip_gts[clip_name] = [gt_t, gt_mid, gt_t1]
                else:
                    clip_preds[clip_name].extend([pred_mid, pred_t1])
                    clip_gts[clip_name].extend([gt_mid, gt_t1])

            if collect_vis:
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
                vis_records.append(
                    {
                        "sample_id": str(sample.get("sample_id", f"s{idx:05d}")),
                        "psnr": p_mid,
                        "ssim": s_mid,
                        "lr_bicubic": lr_bic.cpu(),
                        "gt": gt_mid.cpu(),
                        "pred": pred_mid.cpu(),
                    }
                )

        mean_tof = 0.0
        if do_tof and clip_preds:
            clip_tofs = [
                compute_warping_error(clip_preds[name], clip_gts[name])
                for name in clip_preds
                if len(clip_preds[name]) >= 2
            ]
            mean_tof = float(sum(clip_tofs) / len(clip_tofs)) if clip_tofs else 0.0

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
