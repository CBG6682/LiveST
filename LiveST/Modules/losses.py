"""FP32 variable-length Charbonnier, temporal consistency, and composite loss modules."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from torch import Tensor

    from LiveST.Utils.config import TrainConfig


class VarlenCharbonnierLoss(nn.Module):
    """Per-sample averaged Charbonnier loss computed strictly in FP32."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, pred: Tensor, target: Tensor, cu_seqlens: Tensor) -> Tensor:
        """Compute batch mean of per-sample mean Charbonnier error.

        Shape:
            pred, target: [L, C] (fp16/fp32)
            cu_seqlens: [B+1] (int32/int64)
            returns: scalar () (fp32)
        """
        num_samples = int(cu_seqlens.numel()) - 1
        if num_samples <= 0 or pred.shape[0] == 0:
            return pred.float().sum() * 0.0

        diff = pred.float() - target.float()
        per_tok = torch.sqrt(diff * diff + self.eps * self.eps).mean(dim=-1)

        cu_long = cu_seqlens.to(device=pred.device, dtype=torch.long)
        lengths = (cu_long[1:] - cu_long[:-1]).clamp(min=0)
        sample_ids = torch.repeat_interleave(
            torch.arange(num_samples, device=pred.device, dtype=torch.long),
            lengths,
            output_size=per_tok.shape[0],
        )

        sample_sums = torch.zeros(num_samples, device=pred.device, dtype=torch.float32)
        sample_sums.scatter_add_(0, sample_ids, per_tok)

        valid = lengths > 0
        if not torch.any(valid):
            return pred.float().sum() * 0.0
        return (sample_sums[valid] / lengths[valid].float()).mean()


class VarlenTemporalConsistencyLoss(nn.Module):
    """FP32 Charbonnier loss matching inter-frame differences (mid - t) and (t1 - mid)."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.charb = VarlenCharbonnierLoss(eps=eps)

    def forward(
        self,
        pred_t: Tensor,
        pred_mid: Tensor,
        pred_t1: Tensor,
        gt_t: Tensor,
        gt_mid: Tensor,
        gt_t1: Tensor,
        cu_hr_b: Tensor,
    ) -> Tensor:
        """Compute symmetric temporal finite-difference consistency loss.

        Shape:
            pred_*, gt_*: [L_hr_half, C] (fp16/fp32)
            cu_hr_b: [B+1] (int32)
            returns: scalar () (fp32)
        """
        diff_fwd_pred = pred_mid.float() - pred_t.float()
        diff_fwd_gt = gt_mid.float() - gt_t.float()
        diff_bwd_pred = pred_t1.float() - pred_mid.float()
        diff_bwd_gt = gt_t1.float() - gt_mid.float()

        loss_fwd = self.charb(diff_fwd_pred, diff_fwd_gt, cu_hr_b)
        loss_bwd = self.charb(diff_bwd_pred, diff_bwd_gt, cu_hr_b)
        return 0.5 * (loss_fwd + loss_bwd)


def _unpack_varlen_patches_fp32(
    tokens: Tensor,
    cu_seqlens: Tensor,
    hw_grid: Tensor,
    patch_size: int = 4,
    cu_list: tuple[int, ...] | list[int] | None = None,
    hw_list: tuple[tuple[int, int], ...] | list[tuple[int, int]] | None = None,
) -> list[Tensor]:
    """Unpack variable-length `[L, p*p*3]` tokens into FP32 `[3, H_i, W_i]` images."""
    if patch_size < 1:
        raise ValueError(f"patch_size must be >= 1, got {patch_size}.")
    p = int(patch_size)
    expected_dim = p * p * 3
    if tokens.ndim != 2 or tokens.shape[1] != expected_dim:
        raise ValueError(
            f"Expected tokens shape (L, {expected_dim}), got {tuple(tokens.shape)}."
        )

    tokens_fp32 = tokens.float()
    cu_cpu = cu_list if cu_list is not None else cu_seqlens.detach().cpu().tolist()
    hw_cpu = hw_list if hw_list is not None else hw_grid.detach().cpu().tolist()

    images: list[Tensor] = []
    for idx, (h_raw, w_raw) in enumerate(hw_cpu):
        start, end = int(cu_cpu[idx]), int(cu_cpu[idx + 1])
        h_p, w_p = int(h_raw), int(w_raw)
        if end <= start or h_p <= 0 or w_p <= 0:
            continue
        seg = tokens_fp32[start:end]
        img = (
            seg.view(h_p, w_p, p, p, 3)
            .permute(4, 0, 2, 1, 3)
            .contiguous()
            .view(3, h_p * p, w_p * p)
        )
        images.append(img)
    return images


class VarlenMultiScaleEdgeLoss(nn.Module):
    """Multi-scale FP32 Charbonnier gradient loss on unpacked variable-length images."""

    def __init__(self, eps: float = 1e-3, scales: int = 2) -> None:
        super().__init__()
        if scales < 1:
            raise ValueError(f"scales must be >= 1, got {scales}.")
        self.eps = float(eps)
        self.scales = int(scales)

    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        cu_seqlens: Tensor,
        hw_grid: Tensor,
        patch_size: int = 4,
        cu_list: tuple[int, ...] | list[int] | None = None,
        hw_list: tuple[tuple[int, int], ...] | list[tuple[int, int]] | None = None,
    ) -> Tensor:
        """Compute batch mean of per-sample multi-scale edge Charbonnier loss.

        Shape:
            pred, target: [L, p*p*3] (fp16/fp32)
            cu_seqlens: [B+1] (int32/int64)
            hw_grid: [B, 2] (int32/int64)
            returns: scalar () (fp32)
        """
        pred_imgs = _unpack_varlen_patches_fp32(
            pred, cu_seqlens, hw_grid, patch_size=patch_size, cu_list=cu_list, hw_list=hw_list
        )
        tgt_imgs = _unpack_varlen_patches_fp32(
            target, cu_seqlens, hw_grid, patch_size=patch_size, cu_list=cu_list, hw_list=hw_list
        )
        if not pred_imgs:
            return pred.float().sum() * 0.0

        eps2 = self.eps * self.eps
        sample_losses: list[Tensor] = []
        for cur_p, cur_t in zip(pred_imgs, tgt_imgs):
            acc = cur_p.new_zeros(())
            valid_scales = 0
            for scale_idx in range(self.scales):
                if scale_idx > 0:
                    if cur_p.shape[-2] < 2 or cur_p.shape[-1] < 2:
                        break
                    cur_p = F.avg_pool2d(cur_p.unsqueeze(0), kernel_size=2, stride=2).squeeze(0)
                    cur_t = F.avg_pool2d(cur_t.unsqueeze(0), kernel_size=2, stride=2).squeeze(0)

                dir_losses: list[Tensor] = []
                if cur_p.shape[-1] > 1:
                    dx_diff = (cur_p[:, :, 1:] - cur_p[:, :, :-1]) - (
                        cur_t[:, :, 1:] - cur_t[:, :, :-1]
                    )
                    dir_losses.append(torch.sqrt(dx_diff * dx_diff + eps2).mean())
                if cur_p.shape[-2] > 1:
                    dy_diff = (cur_p[:, 1:, :] - cur_p[:, :-1, :]) - (
                        cur_t[:, 1:, :] - cur_t[:, :-1, :]
                    )
                    dir_losses.append(torch.sqrt(dy_diff * dy_diff + eps2).mean())
                if dir_losses:
                    acc = acc + sum(dir_losses) / float(len(dir_losses))
                    valid_scales += 1

            if valid_scales > 0:
                sample_losses.append(acc / float(valid_scales))

        if not sample_losses:
            return pred.float().sum() * 0.0
        return torch.stack(sample_losses).mean()


class VarlenFFTLoss(nn.Module):
    """FP32 2D orthonormal FFT Charbonnier loss on unpacked variable-length images."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        cu_seqlens: Tensor,
        hw_grid: Tensor,
        patch_size: int = 4,
        cu_list: tuple[int, ...] | list[int] | None = None,
        hw_list: tuple[tuple[int, int], ...] | list[tuple[int, int]] | None = None,
    ) -> Tensor:
        """Compute batch mean of per-sample complex-spectrum Charbonnier loss.

        Shape:
            pred, target: [L, p*p*3] (fp16/fp32)
            cu_seqlens: [B+1] (int32/int64)
            hw_grid: [B, 2] (int32/int64)
            returns: scalar () (fp32)
        """
        pred_imgs = _unpack_varlen_patches_fp32(
            pred, cu_seqlens, hw_grid, patch_size=patch_size, cu_list=cu_list, hw_list=hw_list
        )
        tgt_imgs = _unpack_varlen_patches_fp32(
            target, cu_seqlens, hw_grid, patch_size=patch_size, cu_list=cu_list, hw_list=hw_list
        )
        if not pred_imgs:
            return pred.float().sum() * 0.0

        eps2 = self.eps * self.eps
        sample_losses: list[Tensor] = []
        for p_img, t_img in zip(pred_imgs, tgt_imgs):
            fft_p = torch.fft.rfft2(p_img.float(), norm="ortho")
            fft_t = torch.fft.rfft2(t_img.float(), norm="ortho")
            diff = fft_p - fft_t
            sample_losses.append(
                torch.sqrt(diff.real * diff.real + diff.imag * diff.imag + eps2).mean()
            )
        return torch.stack(sample_losses).mean()


class LiteSTKLoss(nn.Module):
    """Fixed-weight composite FP32 loss for Stage 1 and Stage 2 LiteST-K training."""

    def __init__(self, train_cfg: TrainConfig) -> None:
        super().__init__()
        self.w_t = float(train_cfg.w_t)
        self.w_t1 = float(train_cfg.w_t1)
        self.w_mid = float(train_cfg.w_mid)
        self.w_aux_lr = float(train_cfg.w_aux_lr)
        self.w_aux_enc = float(getattr(train_cfg, "w_aux_enc", 0.0))
        self.w_temp = float(train_cfg.w_temp)
        self.w_edge = float(getattr(train_cfg, "w_edge", 0.0))
        self.w_fft = float(getattr(train_cfg, "w_fft", 0.0))

        self.charb = VarlenCharbonnierLoss(eps=train_cfg.charb_eps)
        self.temp_loss = VarlenTemporalConsistencyLoss(eps=train_cfg.charb_eps)
        self.edge_loss = VarlenMultiScaleEdgeLoss(eps=train_cfg.charb_eps, scales=2)
        self.fft_loss = VarlenFFTLoss(eps=train_cfg.charb_eps)

    def forward(
        self,
        outputs: Any,
        batch: Any,
        stage: int,
    ) -> tuple[Tensor, dict[str, float]]:
        """Compute total weighted loss and scalar logging dictionary.

        Stage 1 omits temporal consistency; Stage 2 enables `w_temp * loss_temp`.
        Optional `aux_lr_enc`, multi-scale edge, and FFT terms are computed in FP32.
        Returns `(total_loss_fp32, logs)`.
        """
        cu_hr_b = outputs.cu_hr_b
        loss_t = self.charb(outputs.pred_t, batch.gt_t, cu_hr_b)
        loss_t1 = self.charb(outputs.pred_t1, batch.gt_t1, cu_hr_b)
        loss_mid = self.charb(outputs.pred_mid, batch.gt_mid, cu_hr_b)

        total = self.w_t * loss_t + self.w_t1 * loss_t1 + self.w_mid * loss_mid
        zero = total.new_zeros(())

        if (
            outputs.aux_lr_mid is not None
            and batch.gt_lr_mid is not None
            and batch.cu_lr_mid is not None
            and self.w_aux_lr > 0.0
        ):
            loss_aux_lr = self.charb(outputs.aux_lr_mid, batch.gt_lr_mid, batch.cu_lr_mid)
            total = total + self.w_aux_lr * loss_aux_lr
        else:
            loss_aux_lr = zero

        aux_lr_enc = getattr(outputs, "aux_lr_enc", None)
        if aux_lr_enc is not None and self.w_aux_enc > 0.0:
            loss_aux_enc = self.charb(aux_lr_enc, batch.x_lr, batch.cu_lr)
            total = total + self.w_aux_enc * loss_aux_enc
        else:
            loss_aux_enc = zero

        if stage >= 2 and self.w_temp > 0.0:
            loss_temp = self.temp_loss(
                outputs.pred_t,
                outputs.pred_mid,
                outputs.pred_t1,
                batch.gt_t,
                batch.gt_mid,
                batch.gt_t1,
                cu_hr_b,
            )
            total = total + self.w_temp * loss_temp
        else:
            loss_temp = zero

        hw_hr_b = getattr(batch, "hw_hr_b", None)
        cu_hr_b_list = getattr(batch, "cu_hr_b_list", None)
        hw_hr_b_list = getattr(batch, "hw_hr_b_list", None)
        if hw_hr_b is not None and self.w_edge > 0.0:
            loss_edge = self.edge_loss(
                outputs.pred_mid,
                batch.gt_mid,
                cu_hr_b,
                hw_hr_b,
                cu_list=cu_hr_b_list,
                hw_list=hw_hr_b_list,
            )
            total = total + self.w_edge * loss_edge
        else:
            loss_edge = zero

        if hw_hr_b is not None and self.w_fft > 0.0:
            loss_fft = self.fft_loss(
                outputs.pred_mid,
                batch.gt_mid,
                cu_hr_b,
                hw_hr_b,
                cu_list=cu_hr_b_list,
                hw_list=hw_hr_b_list,
            )
            total = total + self.w_fft * loss_fft
        else:
            loss_fft = zero

        logs = {
            "loss_total": float(total.detach().item()),
            "loss_t": float(loss_t.detach().item()),
            "loss_t1": float(loss_t1.detach().item()),
            "loss_mid": float(loss_mid.detach().item()),
            "loss_aux_lr": float(loss_aux_lr.detach().item()),
            "loss_aux_enc": float(loss_aux_enc.detach().item()),
            "loss_temp": float(loss_temp.detach().item()),
            "loss_edge": float(loss_edge.detach().item()),
            "loss_fft": float(loss_fft.detach().item()),
        }
        return total, logs
