"""LiteST-K model assembly combining Stem, VarlenTrunk, TemporalInterpolator, and SharedDecoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from varlen_convolution import PatchEmbed, VarlenConv2d

from LiveST.Modules.decoder import AuxLRHead, VarlenSharedDecoder
from LiveST.Modules.interpolator import VarlenTemporalInterpolator
from LiveST.Modules.trunk import VarlenTrunk
from LiveST.Utils.config import ModelConfig

if TYPE_CHECKING:
    from torch import Tensor

    from LiveST.Data.collator import VarlenSTVSRBatch


@dataclass
class LiteSTKOutput:
    """Packed output container for LiteST-K predictions."""

    pred_t: Tensor
    pred_t1: Tensor
    pred_mid: Tensor
    aux_lr_mid: Tensor | None
    cu_hr_b: Tensor
    hw_hr_b: Tensor
    aux_lr_enc: Tensor | None = None


def _make_activation(name: str, num_channels: int) -> nn.Module:
    if name == "gelu":
        return nn.GELU()
    if name == "prelu":
        return nn.PReLU(num_parameters=num_channels)
    raise ValueError(f"Unsupported activation={name!r}; expected 'gelu' or 'prelu'.")


class LiteSTK(nn.Module):
    """Flow-free varlen 2-frame STVSR network with shared 3B decoder and residual bicubic."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.track = cfg.track
        self.enable_t_embed = bool(cfg.enable_t_embed)

        # --- Stem (LR patch space) ---
        self.patch_embed = PatchEmbed(
            out_channels=cfg.c0,
            kernel_size=cfg.stem_kernel,
            in_channels=cfg.in_patch_channels,
            dtype=torch.float32,
        )
        self.stem_act = _make_activation(cfg.activation, cfg.c0)
        if cfg.use_stem_refine_conv:
            self.stem_refine: nn.Module | None = VarlenConv2d(
                cfg.c0, cfg.c0, kernel_size=3, stride=1, dtype=torch.float32
            )
            self.stem_refine_act: nn.Module | None = _make_activation(cfg.activation, cfg.c0)
        else:
            self.stem_refine = None
            self.stem_refine_act = None

        # --- Track Entry (projects stem features into trunk grid) ---
        # Track B (x2) downsamples 90x160 -> 45x80 with stride=2; Track A (x4) stays at 45x80.
        entry_stride = 2 if cfg.track == "B" else 1
        self.track_entry = VarlenConv2d(
            cfg.c0, cfg.c_t, kernel_size=3, stride=entry_stride, dtype=torch.float32
        )
        self.entry_act = _make_activation(cfg.activation, cfg.c_t)

        # --- Trunk Encoder (2B interleaved frames) ---
        self.trunk = VarlenTrunk(
            dim=cfg.c_t,
            depth=cfg.l_trunk,
            num_heads_q=cfg.num_heads_q,
            num_heads_kv=cfg.num_heads_kv,
            mlp_ratio=cfg.mlp_ratio,
            use_peg=cfg.use_peg,
            peg_every_n=cfg.peg_every_n,
            use_attn=cfg.use_trunk_attn,
            use_rope_2d=cfg.use_rope_2d,
            use_pair_attn=cfg.use_trunk_pair_attn,
            use_frame_embed=cfg.use_frame_embed,
        )

        # --- Cross-Attention Temporal Interpolator (B midpoint frames) ---
        self.interpolator = VarlenTemporalInterpolator(
            dim=cfg.c_t,
            depth=cfg.l_interp,
            num_heads_q=cfg.num_heads_q,
            num_heads_kv=cfg.num_heads_kv,
            mlp_ratio=cfg.mlp_ratio,
            enable_t_embed=cfg.enable_t_embed,
            use_rope_2d=cfg.use_rope_2d,
            use_frame_embed=cfg.use_frame_embed,
            kv_stride=cfg.interp_kv_stride,
        )

        # --- Shared 3B Decoder ---
        self.decoder = VarlenSharedDecoder(
            c_t=cfg.c_t,
            c0=cfg.c0,
            track=cfg.track,
            use_skip=cfg.use_skip,
            skip_fuse=cfg.skip_fuse,
            mixer_type=cfg.decoder_mixer,
            mixer_depth=cfg.decoder_mixer_depth,
            mixer_hi_res=cfg.decoder_mixer_hi_res,
            track_a_upsample=cfg.track_a_upsample,
            in_patch_channels=cfg.in_patch_channels,
            use_gated_mid_bicubic=cfg.use_gated_mid_bicubic,
        )

        # --- Motion-Aware Gated Midpoint Skip ---
        self.mid_skip_gate: nn.Linear | None = (
            nn.Linear(3 * cfg.c0, 2 * cfg.c0, bias=True)
            if (cfg.use_skip and cfg.use_gated_mid_skip)
            else None
        )

        # --- Training-only Auxiliary LR Midpoint Head ---
        self.aux_lr_head: AuxLRHead | None = (
            AuxLRHead(
                c_t=cfg.c_t,
                track=cfg.track,
                in_patch_channels=cfg.in_patch_channels,
            )
            if cfg.use_aux_lr_head
            else None
        )

        # --- Training-only Auxiliary LR Encoder Reconstruction Head ---
        self.aux_enc_head: AuxLRHead | None = (
            AuxLRHead(
                c_t=cfg.c_t,
                track=cfg.track,
                in_patch_channels=cfg.in_patch_channels,
                init_scale=0.03,
                res_scale_init=0.1,
            )
            if cfg.use_aux_enc_head
            else None
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize weights across all submodules while preserving ICNR on upsamplers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.PReLU):
                nn.init.constant_(module.weight, 0.25)

        self.patch_embed.reset_parameters()
        if isinstance(self.stem_refine, VarlenConv2d):
            self.stem_refine.reset_parameters()
        self.track_entry.reset_parameters()
        self.trunk.reset_parameters()

        # Re-init mid_skip_gate to zero after the nn.Linear loop so sigmoid(0) = 0.5 at step 0.
        if self.mid_skip_gate is not None:
            nn.init.zeros_(self.mid_skip_gate.weight)
            nn.init.zeros_(self.mid_skip_gate.bias)
        if hasattr(self.interpolator, "reset_parameters"):
            self.interpolator.reset_parameters()

        # Re-apply ICNR initialization on sub-pixel upsampling convolutions last.
        self.decoder.reset_parameters()
        if self.aux_lr_head is not None:
            self.aux_lr_head.reset_parameters()
        if self.aux_enc_head is not None:
            self.aux_enc_head.reset_parameters()

    def forward(self, batch: VarlenSTVSRBatch) -> LiteSTKOutput:
        """Run end-to-end 2-frame STVSR forward pass on a packed varlen batch.

        Shape:
            batch.x_lr: [L_lr, 48] (fp16) -> 2B interleaved frames [pair0_t, pair0_t1, ...]
            batch.bicubic_3b: [L_hr_3b, 48] (fp16) -> [2B endpoints, B midpoints]
            returns LiteSTKOutput:
                pred_t: [L_hr_half, 48] (fp16)
                pred_t1: [L_hr_half, 48] (fp16)
                pred_mid: [L_hr_half, 48] (fp16)
                aux_lr_mid: [L_lr_half, 48] (fp16) | None (training only)
                cu_hr_b: [B+1] (int32)
                hw_hr_b: [B, 2] (int32)
                aux_lr_enc: [L_lr, 48] (fp16/fp32) | None (training only)
        """
        # 1. PatchEmbed + Stem refinement on 2B LR frames.
        s_stem, cu_stem, hw_stem = self.patch_embed(batch.x_lr, batch.cu_lr, batch.hw_lr)
        s_stem = self.stem_act(s_stem)
        if self.stem_refine is not None and self.stem_refine_act is not None:
            s_ref, cu_stem, hw_stem = self.stem_refine(s_stem, cu_stem, hw_stem)
            s_stem = s_stem + self.stem_refine_act(s_ref.to(s_stem.dtype))

        # 2. Track entry projection into the shared trunk grid.
        f_in, cu_tr, hw_tr = self.track_entry(s_stem, cu_stem, hw_stem)
        f_in = self.entry_act(f_in)

        # 3. Trunk encoder over 2B interleaved frames.
        f_all = self.trunk(
            f_in,
            cu_seqlens=cu_tr,
            grid_hw=hw_tr,
            max_seqlen=batch.max_seqlen_tr,
            coords=batch.coords_tr,
            tr_frame_id=batch.tr_frame_id,
        )

        # 4. Cross-attention temporal interpolation for B midpoint frames.
        f_mid = self.interpolator(
            f_all=f_all,
            cu_tr=cu_tr,
            hw_tr=hw_tr,
            idx_tr_t=batch.idx_tr_t,
            idx_tr_t1=batch.idx_tr_t1,
            cu_mid_tr=batch.cu_mid_tr,
            max_seqlen_tr=batch.max_seqlen_tr,
            max_seqlen_kv=batch.max_seqlen_kv,
            t_vals=batch.t_vals if self.enable_t_embed else None,
            batch_id_tr_mid=batch.batch_id_tr_mid if self.enable_t_embed else None,
            coords_q=batch.coords_mid_tr,
            coords_kv=batch.coords_kv,
            kv_frame_id=batch.kv_frame_id,
            hw_mid_tr=batch.hw_mid_tr,
        )

        # 5. Interpolate stem skip features for the B midpoint frames and pack 3B.
        s_stem_3b: Tensor | None = None
        if self.cfg.use_skip:
            s_stem_t = s_stem.index_select(0, batch.idx_lr_t)
            s_stem_t1 = s_stem.index_select(0, batch.idx_lr_t1)
            if self.mid_skip_gate is not None:
                gate_in = torch.cat([s_stem_t, s_stem_t1, (s_stem_t1 - s_stem_t).abs()], dim=-1)
                g_t, g_t1 = (
                    torch.sigmoid(self.mid_skip_gate(gate_in)).to(s_stem_t.dtype).chunk(2, dim=-1)
                )
                if self.enable_t_embed:
                    t_stem = batch.t_per_tok_stem.to(s_stem_t.dtype)
                    s_stem_mid = (2.0 * (1.0 - t_stem) * g_t) * s_stem_t + (
                        2.0 * t_stem * g_t1
                    ) * s_stem_t1
                else:
                    s_stem_mid = g_t * s_stem_t + g_t1 * s_stem_t1
            elif self.enable_t_embed:
                t_stem = batch.t_per_tok_stem.to(s_stem_t.dtype)
                s_stem_mid = (1.0 - t_stem) * s_stem_t + t_stem * s_stem_t1
            else:
                s_stem_mid = 0.5 * (s_stem_t + s_stem_t1)
            s_stem_3b = torch.cat([s_stem, s_stem_mid], dim=0)

        # 6. Shared 3B decoder + residual bicubic addition in 48-channel patch space.
        f_3b = torch.cat([f_all, f_mid], dim=0)
        res_3b, _, _, mid_bic_logits = self.decoder(
            f_3b=f_3b,
            cu_3b=batch.cu_3b_tr,
            hw_3b=batch.hw_3b_tr,
            s_stem_3b=s_stem_3b,
            cu_stem_3b=batch.cu_3b_stem,
            hw_stem_3b=batch.hw_3b_stem,
            target_hr_hw=batch.target_hr_hw_3b,
            max_seqlen_mixer=batch.max_seqlen_dec_mid,
            l_tr_2b=batch.l_tr_2b,
            l_dec_2b=batch.l_dec_2b,
            cu_dec_mid=batch.cu_dec_mid,
            hw_dec_mid=batch.hw_dec_mid,
            target_hr_hw_mid=batch.hw_hr_b,
            return_mid_gate=True,
        )

        # Split [2B endpoints, B midpoints] using precomputed zero-sync indices.
        bic_2b = batch.bicubic_3b[: batch.l_hr_2b]
        res_2b = res_3b[: batch.l_hr_2b]
        res_mid = res_3b[batch.l_hr_2b :]
        pred_2b = res_2b.to(bic_2b.dtype) + bic_2b
        pred_t = pred_2b.index_select(0, batch.idx_hr_t)
        pred_t1 = pred_2b.index_select(0, batch.idx_hr_t1)

        if mid_bic_logits is not None:
            bic_t = bic_2b.index_select(0, batch.idx_hr_t)
            bic_t1 = bic_2b.index_select(0, batch.idx_hr_t1)
            # Compute convex sigmoid blending in FP32 over [L_hr_mid, 16, 1] for (py, px, 3).
            logits = mid_bic_logits.float().view(-1, 16, 1)
            if self.enable_t_embed and batch.t_per_tok_hr is not None:
                t_hr = batch.t_per_tok_hr.float().clamp(1e-4, 1.0 - 1e-4).view(-1, 1, 1)
                logits = logits + torch.log((1.0 - t_hr) / t_hr)
            alpha = torch.sigmoid(logits)
            pred_mid = (
                alpha * bic_t.float().view(-1, 16, 3)
                + (1.0 - alpha) * bic_t1.float().view(-1, 16, 3)
            ).reshape(-1, 48) + res_mid.float()
            pred_mid = pred_mid.to(batch.bicubic_3b.dtype)
        else:
            pred_mid = res_mid.to(batch.bicubic_3b.dtype) + batch.bicubic_3b[batch.l_hr_2b :]

        # 7. Training-only auxiliary LR midpoint prediction.
        aux_lr_mid: Tensor | None = None
        if self.training and self.aux_lr_head is not None:
            aux_res = self.aux_lr_head(
                f_mid=f_mid,
                cu_mid=batch.cu_mid_tr,
                hw_mid=batch.hw_mid_tr,
                target_lr_hw=batch.hw_mid_lr,
            )
            x_lr_t = batch.x_lr.index_select(0, batch.idx_lr_t)
            x_lr_t1 = batch.x_lr.index_select(0, batch.idx_lr_t1)
            if self.enable_t_embed:
                t_lr = batch.t_per_tok_stem.to(x_lr_t.dtype)
                lr_base = (1.0 - t_lr) * x_lr_t + t_lr * x_lr_t1
            else:
                lr_base = 0.5 * (x_lr_t + x_lr_t1)
            aux_lr_mid = aux_res.to(lr_base.dtype) + lr_base

        # 8. Training-only direct auxiliary LR endpoint reconstruction from the encoder.
        aux_lr_enc: Tensor | None = None
        if self.training and self.aux_enc_head is not None:
            aux_enc_raw = self.aux_enc_head(
                f_mid=f_all,
                cu_mid=cu_tr,
                hw_mid=hw_tr,
                target_lr_hw=batch.hw_lr,
            )
            aux_lr_enc = (aux_enc_raw.float() + 0.5).to(batch.x_lr.dtype)

        return LiteSTKOutput(
            pred_t=pred_t,
            pred_t1=pred_t1,
            pred_mid=pred_mid,
            aux_lr_mid=aux_lr_mid,
            cu_hr_b=batch.cu_hr_b,
            hw_hr_b=batch.hw_hr_b,
            aux_lr_enc=aux_lr_enc,
        )


def build_litest_k(cfg: ModelConfig) -> LiteSTK:
    """Factory function to construct a LiteSTK model from a ModelConfig."""
    return LiteSTK(cfg)
