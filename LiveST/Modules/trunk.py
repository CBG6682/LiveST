"""Variable-length transformer trunk blocks using VarlenSelfAttention1D and PEG."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from varlen_convolution import ConvMeta, build_meta
from varlen_transformer import RoPE1D, RoPE2D, VarlenSelfAttention1D
from varlen_transformer.ops import varlen_gqa_attention, varlen_vision_self_gqa

from LiveST.Modules.norm_mlp import SwiGLUMLP, VarlenPEG, VarlenRMSNorm

if TYPE_CHECKING:
    from torch import Tensor


def _mlp_hidden_dim(dim: int, mlp_ratio: float) -> int:
    """Compute MLP hidden dimension rounded up to a multiple of 16."""
    return max(16, int(math.ceil(dim * mlp_ratio / 16.0)) * 16)


class VarlenTrunkBlock(nn.Module):
    """Single trunk block: optional PEG -> optional Self-Attention -> SwiGLU MLP."""

    def __init__(
        self,
        dim: int,
        num_heads_q: int,
        num_heads_kv: int,
        mlp_ratio: float = 2.0,
        use_peg: bool = True,
        use_attn: bool = True,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.use_peg = bool(use_peg)
        self.use_attn = bool(use_attn)

        self.peg = VarlenPEG(self.dim, kernel_size=3) if self.use_peg else None
        if self.use_attn:
            self.norm1 = VarlenRMSNorm(self.dim)
            self.attn = VarlenSelfAttention1D(
                d_model=self.dim,
                num_heads_q=num_heads_q,
                num_heads_kv=num_heads_kv,
                is_causal=False,
            )
        else:
            self.norm1 = None
            self.attn = None

        self.norm2 = VarlenRMSNorm(self.dim)
        self.mlp = SwiGLUMLP(self.dim, hidden_dim=_mlp_hidden_dim(self.dim, mlp_ratio))

    def forward(
        self,
        x: Tensor,
        cu_seqlens: Tensor,
        grid_hw: Tensor,
        max_seqlen: int,
        rope_1d: RoPE1D | None = None,
        conv_meta: ConvMeta | None = None,
        cos_2d: Tensor | None = None,
        sin_2d: Tensor | None = None,
    ) -> Tensor:
        """Apply one trunk block over packed 2D feature tokens.

        Shape:
            x: [L_tr, C_t] (fp16/fp32) -> [L_tr, C_t] (same dtype as x)
            cu_seqlens: [2B+1] (int32)
            grid_hw: [2B, 2] (int32)
            cos_2d, sin_2d: [L_tr, d_h/2] or RoPE2D output (fp16) | None
        """
        if x.shape[0] == 0:
            return x
        if self.peg is not None:
            x = self.peg(x, cu_seqlens, grid_hw, meta=conv_meta)
        if self.attn is not None and self.norm1 is not None:
            x_q = self.norm1(x).to(torch.float16).contiguous()
            cu_q = cu_seqlens.contiguous()
            if cos_2d is not None and sin_2d is not None:
                attn_out = varlen_vision_self_gqa(
                    x=x_q,
                    w_qkv=self.attn.qkv_proj.weight.to(torch.float16),
                    w_out=self.attn.out_proj.weight.to(torch.float16),
                    cu_seqlens=cu_q,
                    cos=cos_2d.to(torch.float16).contiguous(),
                    sin=sin_2d.to(torch.float16).contiguous(),
                    max_seqlen=max_seqlen,
                    h_q=self.attn.num_heads_q,
                    h_kv=self.attn.num_heads_kv,
                )
            else:
                cos, sin = (
                    rope_1d.get_cos_sin(seq_len=max_seqlen, device=x_q.device, dtype=torch.float16)
                    if rope_1d is not None
                    else (None, None)
                )
                attn_out = varlen_gqa_attention(
                    x=x_q,
                    w_qkv=self.attn.qkv_proj.weight.to(torch.float16),
                    w_out=self.attn.out_proj.weight.to(torch.float16),
                    cu_seqlens_q=cu_q,
                    max_seqlen_q=max_seqlen,
                    h_q=self.attn.num_heads_q,
                    h_kv=self.attn.num_heads_kv,
                    cos=cos,
                    sin=sin,
                    is_causal=self.attn.is_causal,
                    offsets=None,
                )
            x = x + attn_out.to(x.dtype)
        x = x + self.mlp(self.norm2(x))
        return x


class VarlenTrunk(nn.Module):
    """Stack of VarlenTrunkBlock layers sharing a single stride-1 ConvMeta for PEG."""

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads_q: int,
        num_heads_kv: int,
        mlp_ratio: float = 2.0,
        use_peg: bool = True,
        peg_every_n: int = 2,
        use_attn: bool = True,
        use_rope_2d: bool = True,
    ) -> None:
        super().__init__()
        if depth <= 0:
            raise ValueError(f"depth must be positive, got {depth}.")
        if peg_every_n <= 0:
            raise ValueError(f"peg_every_n must be positive, got {peg_every_n}.")

        self.dim = int(dim)
        self.depth = int(depth)
        self.use_rope_2d = bool(use_rope_2d)
        self.rope_2d: RoPE2D | None = (
            RoPE2D(head_dim=64) if (self.use_rope_2d and use_attn) else None
        )
        self.blocks = nn.ModuleList(
            [
                VarlenTrunkBlock(
                    dim=self.dim,
                    num_heads_q=num_heads_q,
                    num_heads_kv=num_heads_kv,
                    mlp_ratio=mlp_ratio,
                    use_peg=use_peg and (idx % peg_every_n == 0),
                    use_attn=use_attn,
                )
                for idx in range(self.depth)
            ]
        )
        self.has_any_peg = any(block.peg is not None for block in self.blocks)
        self.norm_out = VarlenRMSNorm(self.dim)

    def forward(
        self,
        x: Tensor,
        cu_seqlens: Tensor,
        grid_hw: Tensor,
        max_seqlen: int,
        coords: Tensor | None = None,
    ) -> Tensor:
        """Run the stacked varlen trunk encoder.

        Shape:
            x: [L_tr, C_t] (fp16/fp32) -> [L_tr, C_t] (same dtype as x)
            cu_seqlens: [2B+1] (int32)
            grid_hw: [2B, 2] (int32)
            coords: [L_tr, 2] (fp32) | None
        """
        if x.shape[0] == 0:
            return x
        conv_meta = build_meta(cu_seqlens, grid_hw, stride=1) if self.has_any_peg else None
        cos_2d: Tensor | None = None
        sin_2d: Tensor | None = None
        if self.rope_2d is not None and coords is not None:
            cos_2d, sin_2d = self.rope_2d(coords, dtype=torch.float16)
        for block in self.blocks:
            x = block(
                x,
                cu_seqlens=cu_seqlens,
                grid_hw=grid_hw,
                max_seqlen=max_seqlen,
                rope_1d=None,
                conv_meta=conv_meta,
                cos_2d=cos_2d,
                sin_2d=sin_2d,
            )
        return self.norm_out(x)
