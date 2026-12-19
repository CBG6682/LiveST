"""Cross-attention temporal interpolator with zero-copy interleaved K/V pairing."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from varlen_convolution import VarlenConv2d
from varlen_transformer import VarlenCrossAttention1D
from varlen_transformer.ops import varlen_cross_gqa_attention

from LiveST.Modules.norm_mlp import SwiGLUMLP, TimeEmbedding, VarlenRMSNorm

if TYPE_CHECKING:
    from torch import Tensor


def _mlp_hidden_dim(dim: int, mlp_ratio: float) -> int:
    """Compute MLP hidden dimension rounded up to a multiple of 16."""
    return max(16, int(math.ceil(dim * mlp_ratio / 16.0)) * 16)


class _VarlenCrossBlock(nn.Module):
    """Pre-norm cross-attention block followed by a SwiGLU MLP."""

    def __init__(
        self,
        dim: int,
        num_heads_q: int,
        num_heads_kv: int,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        self.norm_q = VarlenRMSNorm(dim)
        self.norm_kv = VarlenRMSNorm(dim)
        self.cross_attn = VarlenCrossAttention1D(
            d_model=dim,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            context_dim=dim,
        )
        self.norm_mlp = VarlenRMSNorm(dim)
        self.mlp = SwiGLUMLP(dim, hidden_dim=_mlp_hidden_dim(dim, mlp_ratio))

    def forward(
        self,
        q: Tensor,
        kv: Tensor,
        cu_seqlens_q: Tensor,
        cu_seqlens_k: Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
    ) -> Tensor:
        """Refine intermediate query tokens using downsampled endpoint K/V tokens.

        Shape:
            q: [L_mid, C_t] (fp16/fp32) -> [L_mid, C_t]
            kv: [L_kv, C_t] (fp16/fp32)
            cu_seqlens_q: [B+1] (int32)
            cu_seqlens_k: [B+1] (int32)
        """
        out = varlen_cross_gqa_attention(
            x=self.norm_q(q).to(torch.float16).contiguous(),
            context=self.norm_kv(kv).to(torch.float16).contiguous(),
            w_q=self.cross_attn.q_proj.weight.to(torch.float16),
            w_kv=self.cross_attn.kv_proj.weight.to(torch.float16),
            w_out=self.cross_attn.out_proj.weight.to(torch.float16),
            cu_seqlens_q=cu_seqlens_q.contiguous(),
            cu_seqlens_k=cu_seqlens_k.contiguous(),
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            h_q=self.cross_attn.num_heads_q,
            h_kv=self.cross_attn.num_heads_kv,
            cos=None,
            sin=None,
            offsets=None,
        )
        q = q + out.to(q.dtype)
        q = q + self.mlp(self.norm_mlp(q))
        return q


class VarlenTemporalInterpolator(nn.Module):
    """Synthesize intermediate-frame trunk features via varlen cross-attention."""

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads_q: int,
        num_heads_kv: int,
        mlp_ratio: float = 2.0,
        enable_t_embed: bool = False,
    ) -> None:
        super().__init__()
        if depth <= 0:
            raise ValueError(f"depth must be positive, got {depth}.")
        self.dim = int(dim)
        self.depth = int(depth)
        self.enable_t_embed = bool(enable_t_embed)

        self.q_fuse = nn.Linear(2 * self.dim, self.dim, bias=False)
        self.t_embed = TimeEmbedding(self.dim) if self.enable_t_embed else None
        self.kv_down = VarlenConv2d(
            self.dim, self.dim, kernel_size=3, stride=2, dtype=torch.float32
        )
        self.blocks = nn.ModuleList(
            [
                _VarlenCrossBlock(
                    dim=self.dim,
                    num_heads_q=num_heads_q,
                    num_heads_kv=num_heads_kv,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(self.depth)
            ]
        )
        self.norm_out = VarlenRMSNorm(self.dim)

    def forward(
        self,
        f_all: Tensor,
        cu_tr: Tensor,
        hw_tr: Tensor,
        idx_tr_t: Tensor,
        idx_tr_t1: Tensor,
        cu_mid_tr: Tensor,
        max_seqlen_tr: int,
        max_seqlen_kv: int,
        t_vals: Tensor | None = None,
        batch_id_tr_mid: Tensor | None = None,
    ) -> Tensor:
        """Interpolate midpoint trunk features from interleaved [t, t+1] endpoints.

        Shape:
            f_all: [L_tr, C_t] (fp16/fp32), packed as [pair0_t, pair0_t1, ...]
            cu_tr: [2B+1] (int32)
            hw_tr: [2B, 2] (int32)
            idx_tr_t, idx_tr_t1: [L_mid] (int64)
            cu_mid_tr: [B+1] (int32)
            t_vals: [B] (fp32) | None
            batch_id_tr_mid: [L_mid] (int64) | None
            returns: f_mid: [L_mid, C_t] (same dtype as f_all)
        """
        l_mid = idx_tr_t.shape[0]
        if f_all.shape[0] == 0 or l_mid == 0:
            return f_all.new_empty((l_mid, self.dim))

        # Build query tokens from paired endpoints without host synchronization.
        f_t = f_all.index_select(0, idx_tr_t)
        f_t1 = f_all.index_select(0, idx_tr_t1)
        q = self.q_fuse(torch.cat([f_t, f_t1], dim=-1))

        if self.t_embed is not None and t_vals is not None and batch_id_tr_mid is not None:
            t_emb = self.t_embed(t_vals).to(q.dtype).index_select(0, batch_id_tr_mid)
            q = q + t_emb

        # Downsample K/V spatially; striding cu_kv by 2 pairs (t, t+1) zero-copy.
        kv_tokens, cu_kv, _ = self.kv_down(f_all, cu_tr, hw_tr)
        kv_tokens = kv_tokens.to(q.dtype)
        cu_k = cu_kv[::2]

        for block in self.blocks:
            q = block(
                q,
                kv_tokens,
                cu_seqlens_q=cu_mid_tr,
                cu_seqlens_k=cu_k,
                max_seqlen_q=max_seqlen_tr,
                max_seqlen_k=max_seqlen_kv,
            )
        return self.norm_out(q)
