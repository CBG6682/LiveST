"""Shared varlen decoder with pluggable spatial mixer (Attention/GDN) and auxiliary LR head."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable, Literal

import torch
import torch.nn as nn

from varlen_convolution import VarlenConv2d, VarlenPixelShuffle, icnr_init_
from varlen_transformer import VarlenSelfAttention1D
from varlen_transformer.ops import varlen_gqa_attention
from vision_deltanet import ScanMode, VisionDeltaBlock, VisionScanCache
from vision_deltanet.ops import apply_vision_deltablock

from LiveST.Modules.norm_mlp import VarlenRMSNorm

if TYPE_CHECKING:
    from torch import Tensor

_UNIDIR_SCAN_SCHEDULE: tuple[ScanMode, ...] = (
    ScanMode.ZIGZAG_HORIZ_FWD,
    ScanMode.ZIGZAG_VERT_FWD,
    ScanMode.ZIGZAG_DIAG_MAIN_FWD,
    ScanMode.ZIGZAG_DIAG_ANTI_FWD,
)


def _make_fan_in_kaiming_init(scale: float = 1.0) -> Callable[[Tensor], Tensor]:
    """Build an initializer using fan_in = shape[0] for VarlenConv2d 2D weight layout (k^2*C_in, C_out)."""

    def _init(t: Tensor) -> Tensor:
        fan_in = max(1, int(t.shape[0]))
        std = scale * math.sqrt(2.0 / fan_in)
        return nn.init.normal_(t, mean=0.0, std=std)

    return _init


class VarlenDecoderMixer(nn.Module):
    """Pluggable spatial token mixer for the decoder stage."""

    def __init__(
        self,
        dim: int,
        mixer_type: Literal["none", "attn", "gdn_unidir", "gdn_bidir"],
        layer_idx: int = 0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.mixer_type = mixer_type
        self.layer_idx = int(layer_idx)

        if mixer_type == "none":
            self.norm = None
            self.mixer = None
        elif mixer_type == "attn":
            if self.dim % 64 != 0:
                raise ValueError(
                    f"mixer_type='attn' requires dim to be divisible by 64, got {self.dim}."
                )
            num_heads = self.dim // 64
            self.norm = VarlenRMSNorm(self.dim)
            self.mixer = VarlenSelfAttention1D(
                d_model=self.dim,
                num_heads_q=num_heads,
                num_heads_kv=num_heads,
                is_causal=False,
            )
        elif mixer_type in ("gdn_unidir", "gdn_bidir"):
            num_q_heads = max(1, (self.dim + 63) // 64)
            num_kv_heads = num_q_heads
            scan_mode = _UNIDIR_SCAN_SCHEDULE[self.layer_idx % len(_UNIDIR_SCAN_SCHEDULE)]
            self.norm = None
            self.mixer = VisionDeltaBlock(
                d_model=self.dim,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                d_k=64,
                d_v=64,
                hidden_dim=2 * self.dim,
                scan_mode=scan_mode,
                bidirectional=(mixer_type == "gdn_bidir"),
            )
        else:
            raise ValueError(
                f"Unsupported mixer_type={mixer_type!r}; expected one of "
                "('none', 'attn', 'gdn_unidir', 'gdn_bidir')."
            )

    def forward(
        self,
        x: Tensor,
        cu_seqlens: Tensor,
        grid_hw: Tensor,
        max_seqlen: int | None = None,
        scan_cache: VisionScanCache | None = None,
    ) -> Tensor:
        """Apply the configured spatial mixer (attn uses external residual; gdn_* fuses PreNorm+residuals+SwiGLU).

        Shape:
            x: [L, D] (fp16/fp32) -> [L, D] (same dtype as x)
            cu_seqlens: [B+1] (int32)
            grid_hw: [B, 2] (int32)
        """
        if x.shape[0] == 0 or self.mixer is None:
            return x
        if self.mixer_type == "attn":
            assert self.norm is not None
            x_norm = self.norm(x)
            y = varlen_gqa_attention(
                x=x_norm.to(torch.float16).contiguous(),
                w_qkv=self.mixer.qkv_proj.weight.to(torch.float16),
                w_out=self.mixer.out_proj.weight.to(torch.float16),
                cu_seqlens_q=cu_seqlens.contiguous(),
                max_seqlen_q=max_seqlen,
                h_q=self.mixer.num_heads_q,
                h_kv=self.mixer.num_heads_kv,
                cos=None,
                sin=None,
                is_causal=False,
                offsets=None,
            )
            return x + y.to(x.dtype)
        m = self.mixer
        y, _ = apply_vision_deltablock(
            x=x.to(torch.float16).contiguous(),
            cu_seqlens=cu_seqlens.to(torch.int32).contiguous(),
            grid_hw=grid_hw.to(torch.int32).contiguous(),
            W_proj=m.W_proj.weight.to(torch.float16),
            conv_weight=m.conv_weight.to(torch.float16),
            A_log=m.A_log.float(),
            dt_bias=m.dt_bias.float(),
            o_norm_weight=m.o_norm_weight.to(torch.float16),
            W_out=m.W_out.weight.to(torch.float16),
            num_q_heads=m.num_q_heads,
            num_kv_heads=m.num_kv_heads,
            norm1_weight=m.norm1_weight.to(torch.float16) if m.norm1_weight is not None else None,
            norm2_weight=m.norm2_weight.to(torch.float16) if m.norm2_weight is not None else None,
            mlp_W_gate_up=(
                m.mlp_W_gate_up.weight.to(torch.float16)
                if m.mlp_W_gate_up is not None
                else None
            ),
            mlp_W_down=(
                m.mlp_W_down.weight.to(torch.float16)
                if m.mlp_W_down is not None
                else None
            ),
            d_k=m.d_k,
            d_v=m.d_v,
            conv_size=m.conv_size,
            chunk_size=m.chunk_size,
            scale=m.scale,
            eps=m.eps,
            allow_neg_eigval=m.allow_neg_eigval,
            beta_guard=m.beta_guard,
            scan_mode=m.scan_mode,
            bidirectional=m.bidirectional,
            bidir_merge_scale=m.bidir_merge_scale,
            scan_cache=scan_cache,
        )
        return y.to(x.dtype)


class VarlenSharedDecoder(nn.Module):
    """Shared 3B-frame decoder producing residual HR patches in 48-channel patch space."""

    def __init__(
        self,
        c_t: int,
        c0: int,
        track: Literal["A", "B"],
        use_skip: bool = True,
        skip_fuse: Literal["add", "concat"] = "add",
        mixer_type: str = "gdn_bidir",
        mixer_depth: int = 2,
        mixer_hi_res: bool = False,
        track_a_upsample: Literal["r2_x2", "r4"] = "r2_x2",
        in_patch_channels: int = 48,
        use_gated_mid_bicubic: bool = True,
        final_init_scale: float = 0.03,
        res_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.final_init_scale = float(final_init_scale)
        self.res_scale_init = float(res_scale_init)
        if track not in ("A", "B"):
            raise ValueError(f"track must be 'A' or 'B', got {track!r}.")
        if skip_fuse not in ("add", "concat"):
            raise ValueError(f"skip_fuse must be 'add' or 'concat', got {skip_fuse!r}.")
        if track_a_upsample not in ("r2_x2", "r4"):
            raise ValueError(
                f"track_a_upsample must be 'r2_x2' or 'r4', got {track_a_upsample!r}."
            )
        if mixer_depth <= 0:
            raise ValueError(f"mixer_depth must be positive, got {mixer_depth}.")
        if c0 % 16 != 0 or in_patch_channels % 16 != 0:
            raise ValueError(
                f"c0 ({c0}) and in_patch_channels ({in_patch_channels}) must be multiples of 16."
            )

        self.c_t = int(c_t)
        self.c0 = int(c0)
        self.track = track
        self.use_skip = bool(use_skip)
        self.skip_fuse = skip_fuse
        self.mixer_type = mixer_type
        self.mixer_depth = int(mixer_depth)
        self.mixer_hi_res = bool(mixer_hi_res)
        self.track_a_upsample = track_a_upsample
        self.in_patch_channels = int(in_patch_channels)
        self.use_gated_mid_bicubic = bool(use_gated_mid_bicubic)
        self.scan_cache = VisionScanCache()
        self._infer_scan_cache = VisionScanCache()

        # Skip fusion projection (Track A fuses at c_t, Track B fuses at c0).
        self.skip_proj: nn.Module | None = None
        if self.use_skip:
            if self.track == "A":
                if self.skip_fuse == "concat":
                    self.skip_proj = nn.Linear(self.c_t + self.c0, self.c_t, bias=False)
                elif self.c0 != self.c_t:
                    self.skip_proj = nn.Linear(self.c0, self.c_t, bias=False)
            elif self.skip_fuse == "concat":
                self.skip_proj = nn.Linear(2 * self.c0, self.c0, bias=False)

        # Upsampling paths.
        if self.track == "A" and self.track_a_upsample == "r4":
            self.up_conv1 = VarlenConv2d(
                self.c_t,
                16 * self.in_patch_channels,
                kernel_size=3,
                stride=1,
                dtype=torch.float32,
            )
            self.ps1 = VarlenPixelShuffle(upscale_factor=4)
            self.up1_act = None
            self.mixers = nn.ModuleList()
            self.refine = None
            self.refine_act = None
            self.refine2 = None
            self.norm_out = VarlenRMSNorm(self.c_t)
            self.up_conv2 = None
            self.ps2 = None
        else:
            self.up_conv1 = VarlenConv2d(
                self.c_t, 4 * self.c0, kernel_size=3, stride=1, dtype=torch.float32
            )
            self.ps1 = VarlenPixelShuffle(upscale_factor=2)
            self.up1_act = nn.PReLU(num_parameters=self.c0)
            if mixer_type == "none":
                self.mixers = nn.ModuleList()
            else:
                self.mixers = nn.ModuleList(
                    [
                        VarlenDecoderMixer(self.c0, mixer_type, layer_idx=i)
                        for i in range(self.mixer_depth)
                    ]
                )
            self.refine = VarlenConv2d(
                self.c0, self.c0, kernel_size=3, stride=1, dtype=torch.float32
            )
            self.refine_act = nn.PReLU(num_parameters=self.c0)
            self.refine2 = VarlenConv2d(
                self.c0, self.c0, kernel_size=3, stride=1, dtype=torch.float32
            )
            self.norm_out = VarlenRMSNorm(self.c0)
            self.up_conv2 = VarlenConv2d(
                self.c0,
                4 * self.in_patch_channels,
                kernel_size=5,
                stride=1,
                dtype=torch.float32,
            )
            self.ps2 = VarlenPixelShuffle(upscale_factor=2)

        self.mid_bic_conv: VarlenConv2d | None = None
        self.mid_bic_ps: VarlenPixelShuffle | None = None
        if self.use_gated_mid_bicubic:
            if self.track == "A" and self.track_a_upsample == "r4":
                self.mid_bic_conv = VarlenConv2d(
                    self.c_t,
                    16 * 16,
                    kernel_size=3,
                    stride=1,
                    dtype=torch.float32,
                )
                self.mid_bic_ps = VarlenPixelShuffle(upscale_factor=4)
            else:
                self.mid_bic_conv = VarlenConv2d(
                    self.c0,
                    4 * 16,
                    kernel_size=3,
                    stride=1,
                    dtype=torch.float32,
                )
                self.mid_bic_ps = VarlenPixelShuffle(upscale_factor=2)

        self.res_scale = nn.Parameter(
            torch.full(
                (self.in_patch_channels,), self.res_scale_init, dtype=torch.float32
            )
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Apply ICNR initialization to upsampling convs and restore mixer init."""
        if self.track == "A" and self.track_a_upsample == "r4":
            icnr_init_(
                self.up_conv1,
                upscale_factor=4,
                initializer=_make_fan_in_kaiming_init(self.final_init_scale),
            )
        else:
            icnr_init_(
                self.up_conv1,
                upscale_factor=2,
                initializer=_make_fan_in_kaiming_init(1.0),
            )
            if self.up_conv2 is not None:
                icnr_init_(
                    self.up_conv2,
                    upscale_factor=2,
                    initializer=_make_fan_in_kaiming_init(self.final_init_scale),
                )
        for m in self.mixers:
            if m.mixer is not None and hasattr(m.mixer, "reset_parameters"):
                m.mixer.reset_parameters()
        nn.init.ones_(self.norm_out.weight)
        nn.init.constant_(self.res_scale, self.res_scale_init)
        if self.mid_bic_conv is not None:
            nn.init.zeros_(self.mid_bic_conv.weight)
            if getattr(self.mid_bic_conv, "bias", None) is not None:
                nn.init.zeros_(self.mid_bic_conv.bias)

    def _fuse_skip(self, feat: Tensor, skip: Tensor | None) -> Tensor:
        if not self.use_skip or skip is None:
            return feat
        skip_cast = skip.to(feat.dtype)
        if self.skip_fuse == "concat":
            assert self.skip_proj is not None
            return self.skip_proj(torch.cat([feat, skip_cast], dim=-1))
        if self.skip_proj is not None:
            skip_cast = self.skip_proj(skip_cast)
        return feat + skip_cast

    def forward(
        self,
        f_3b: Tensor,
        cu_3b: Tensor,
        hw_3b: Tensor,
        s_stem_3b: Tensor | None,
        cu_stem_3b: Tensor | None,
        hw_stem_3b: Tensor | None,
        target_hr_hw: Tensor,
        max_seqlen_mixer: int | None = None,
        l_tr_2b: int | None = None,
        l_dec_2b: int | None = None,
        cu_dec_mid: Tensor | None = None,
        hw_dec_mid: Tensor | None = None,
        target_hr_hw_mid: Tensor | None = None,
        return_mid_gate: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """Decode packed 3B trunk features to residual HR patches.

        Shape:
            f_3b: [L_tr_3b, C_t] (fp16/fp32)
            cu_3b: [3B+1] (int32), hw_3b: [3B, 2] (int32)
            s_stem_3b: [L_stem_3b, C0] (fp16/fp32) | None
            cu_stem_3b: [3B+1] (int32) | None, hw_stem_3b: [3B, 2] (int32) | None
            target_hr_hw: [3B, 2] (int32)
            cu_dec_mid: [B+1] (int32) | None, hw_dec_mid: [B, 2] (int32) | None
            target_hr_hw_mid: [B, 2] (int32) | None
            returns:
                return_mid_gate=False: (pred_res_3b: [L_hr_3b, 48], cu_hr_3b: [3B+1], hw_hr_3b: [3B, 2])
                return_mid_gate=True: (..., mid_bic_logits: [L_hr_mid, 16] (fp32) | None)
        """
        if f_3b.shape[0] == 0:
            empty_out = f_3b.new_empty((0, self.in_patch_channels))
            if return_mid_gate:
                empty_gate = (
                    f_3b.new_empty((0, 16), dtype=torch.float32)
                    if self.use_gated_mid_bicubic
                    else None
                )
                return empty_out, cu_3b, target_hr_hw, empty_gate
            return empty_out, cu_3b, target_hr_hw

        num_b = (cu_3b.numel() - 1) // 3
        tgt_hr_mid = (
            target_hr_hw_mid if target_hr_hw_mid is not None else target_hr_hw[2 * num_b :]
        )
        mid_bic_logits: Tensor | None = None

        if self.track == "A" and self.track_a_upsample == "r4":
            x = self._fuse_skip(f_3b, s_stem_3b)
            x = self.norm_out(x)
            if (
                self.mid_bic_conv is not None
                and self.mid_bic_ps is not None
                and l_tr_2b is not None
            ):
                cu_m = (cu_3b[2 * num_b :] - l_tr_2b).contiguous()
                hw_m = hw_3b[2 * num_b :].contiguous()
                g_x, cu_g, hw_g = self.mid_bic_conv(x[l_tr_2b:], cu_m, hw_m)
                mid_bic_logits, _, _ = self.mid_bic_ps(
                    g_x, cu_g, hw_g, target_hw=tgt_hr_mid
                )
                mid_bic_logits = mid_bic_logits.float()
            x, cu_x, hw_x = self.up_conv1(x, cu_3b, hw_3b)
            pred_res, cu_hr, hw_hr = self.ps1(x, cu_x, hw_x, target_hw=target_hr_hw)
            pred_res = pred_res * self.res_scale.to(pred_res.dtype)
            if return_mid_gate:
                return pred_res.to(f_3b.dtype), cu_hr, hw_hr, mid_bic_logits
            return pred_res.to(f_3b.dtype), cu_hr, hw_hr

        if self.track == "A":
            x = self._fuse_skip(f_3b, s_stem_3b)
            x, cu_x, hw_x = self.up_conv1(x, cu_3b, hw_3b)
            x, cu_mid, hw_mid = self.ps1(x, cu_x, hw_x)
        else:
            x, cu_x, hw_x = self.up_conv1(f_3b, cu_3b, hw_3b)
            x, cu_mid, hw_mid = self.ps1(x, cu_x, hw_x, target_hw=hw_stem_3b)
            x = self._fuse_skip(x, s_stem_3b)

        assert self.up1_act is not None
        x = self.up1_act(x.to(f_3b.dtype))
        if len(self.mixers) > 0:
            active_cache = (
                self._infer_scan_cache
                if torch.is_inference_mode_enabled()
                else self.scan_cache
            )
            for mixer in self.mixers:
                x = mixer(
                    x,
                    cu_seqlens=cu_mid,
                    grid_hw=hw_mid,
                    max_seqlen=max_seqlen_mixer,
                    scan_cache=active_cache,
                )

        assert (
            self.refine is not None
            and self.refine_act is not None
            and self.refine2 is not None
        )
        assert self.up_conv2 is not None and self.ps2 is not None
        x_ref, cu_mid, hw_mid = self.refine(x, cu_mid, hw_mid)
        x_ref = self.refine_act(x_ref.to(f_3b.dtype))
        x_ref, cu_mid, hw_mid = self.refine2(x_ref, cu_mid, hw_mid)
        x = x + x_ref.to(f_3b.dtype)
        x = self.norm_out(x)
        if (
            self.mid_bic_conv is not None
            and self.mid_bic_ps is not None
            and l_dec_2b is not None
        ):
            cu_m = (
                cu_dec_mid
                if cu_dec_mid is not None
                else (cu_mid[2 * num_b :] - l_dec_2b).contiguous()
            )
            hw_m = (
                hw_dec_mid
                if hw_dec_mid is not None
                else hw_mid[2 * num_b :].contiguous()
            )
            g_x, cu_g, hw_g = self.mid_bic_conv(x[l_dec_2b:], cu_m, hw_m)
            mid_bic_logits, _, _ = self.mid_bic_ps(
                g_x, cu_g, hw_g, target_hw=tgt_hr_mid
            )
            mid_bic_logits = mid_bic_logits.float()
        x, cu_mid, hw_mid = self.up_conv2(x, cu_mid, hw_mid)
        pred_res, cu_hr, hw_hr = self.ps2(x, cu_mid, hw_mid, target_hw=target_hr_hw)
        pred_res = pred_res * self.res_scale.to(pred_res.dtype)
        if return_mid_gate:
            return pred_res.to(f_3b.dtype), cu_hr, hw_hr, mid_bic_logits
        return pred_res.to(f_3b.dtype), cu_hr, hw_hr


class AuxLRHead(nn.Module):
    """Training-only auxiliary head predicting midpoint LR patch residuals."""

    def __init__(
        self,
        c_t: int,
        track: Literal["A", "B"],
        in_patch_channels: int = 48,
        init_scale: float = 0.03,
        res_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        if track not in ("A", "B"):
            raise ValueError(f"track must be 'A' or 'B', got {track!r}.")
        self.c_t = int(c_t)
        self.track = track
        self.in_patch_channels = int(in_patch_channels)
        self.init_scale = float(init_scale)
        self.res_scale_init = float(res_scale_init)

        if self.track == "B":
            self.up_conv = VarlenConv2d(
                self.c_t,
                4 * self.in_patch_channels,
                kernel_size=3,
                stride=1,
                dtype=torch.float32,
            )
            self.ps = VarlenPixelShuffle(upscale_factor=2)
            self.conv = None
        else:
            self.up_conv = None
            self.ps = None
            self.conv = VarlenConv2d(
                self.c_t,
                self.in_patch_channels,
                kernel_size=3,
                stride=1,
                dtype=torch.float32,
            )

        self.norm_out = VarlenRMSNorm(self.c_t)
        self.res_scale = nn.Parameter(
            torch.full((self.in_patch_channels,), self.res_scale_init, dtype=torch.float32)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Apply scaled fan-in-correct initialization for Track B and Track A aux heads."""
        if self.up_conv is not None:
            icnr_init_(
                self.up_conv,
                upscale_factor=2,
                initializer=_make_fan_in_kaiming_init(self.init_scale),
            )
        elif self.conv is not None:
            init_fn = _make_fan_in_kaiming_init(self.init_scale)
            with torch.no_grad():
                init_fn(self.conv.weight)
        nn.init.ones_(self.norm_out.weight)
        nn.init.constant_(self.res_scale, self.res_scale_init)

    def forward(
        self,
        f_mid: Tensor,
        cu_mid: Tensor,
        hw_mid: Tensor,
        target_lr_hw: Tensor,
    ) -> Tensor:
        """Predict residual LR patches for the interpolated midpoint frame.

        Shape:
            f_mid: [L_mid_tr, C_t] (fp16/fp32)
            cu_mid: [B+1] (int32), hw_mid: [B, 2] (int32)
            target_lr_hw: [B, 2] (int32)
            returns: [L_lr_mid, 48] (same dtype as f_mid)
        """
        if f_mid.shape[0] == 0:
            return f_mid.new_empty((0, self.in_patch_channels))
        x_in = self.norm_out(f_mid)
        if self.track == "B":
            assert self.up_conv is not None and self.ps is not None
            x, cu_x, hw_x = self.up_conv(x_in, cu_mid, hw_mid)
            out, _, _ = self.ps(x, cu_x, hw_x, target_hw=target_lr_hw)
        else:
            assert self.conv is not None
            out, _, _ = self.conv(x_in, cu_mid, hw_mid)
        out = out * self.res_scale.to(out.dtype)
        return out.to(f_mid.dtype)
