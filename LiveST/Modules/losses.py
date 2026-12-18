"""FP32 variable-length Charbonnier, temporal consistency, and composite loss modules."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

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


class LiteSTKLoss(nn.Module):
    """Fixed-weight composite FP32 loss for Stage 1 and Stage 2 LiteST-K training."""

    def __init__(self, train_cfg: TrainConfig) -> None:
        super().__init__()
        self.w_t = float(train_cfg.w_t)
        self.w_t1 = float(train_cfg.w_t1)
        self.w_mid = float(train_cfg.w_mid)
        self.w_aux_lr = float(train_cfg.w_aux_lr)
        self.w_temp = float(train_cfg.w_temp)

        self.charb = VarlenCharbonnierLoss(eps=train_cfg.charb_eps)
        self.temp_loss = VarlenTemporalConsistencyLoss(eps=train_cfg.charb_eps)

    def forward(
        self,
        outputs: Any,
        batch: Any,
        stage: int,
    ) -> tuple[Tensor, dict[str, float]]:
        """Compute total weighted loss and scalar logging dictionary.

        Stage 1 omits temporal consistency; Stage 2 enables `w_temp * loss_temp`.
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

        logs = {
            "loss_total": float(total.detach().item()),
            "loss_t": float(loss_t.detach().item()),
            "loss_t1": float(loss_t1.detach().item()),
            "loss_mid": float(loss_mid.detach().item()),
            "loss_aux_lr": float(loss_aux_lr.detach().item()),
            "loss_temp": float(loss_temp.detach().item()),
        }
        return total, logs
