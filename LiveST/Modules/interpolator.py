"""Cross-attention temporal interpolator with zero-copy interleaved K/V pairing."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from varlen_convolution import ConvMeta, VarlenConv2d, build_meta
from varlen_transformer import RoPE2D, VarlenCrossAttention1D
from varlen_transformer.ops import varlen_cross_gqa_attention, varlen_vision_sra_gqa

from LiveST.Modules.norm_mlp import SwiGLUMLP, TimeEmbedding, VarlenPEG, VarlenRMSNorm

if TYPE_CHECKING:
    from torch import Tensor


def _mlp_hidden_dim(dim: int, mlp_ratio: float) -> int:
    """Compute MLP hidden dimension rounded up to a multiple of 16."""
    return max(16, int(math.ceil(dim * mlp_ratio / 16.0)) * 16)


class _VarlenCrossBlock(nn.Module):
    """Pre-norm cross-attention block with optional PEG and SwiGLU MLP."""

    def __init__(
        self,
        dim: int,
        num_heads_q: int,
        num_heads_kv: int,
        mlp_ratio: float = 2.0,
        use_block_peg: bool = False,
    ) -> None:
        super().__init__()
        self.use_block_peg = bool(use_block_peg)
        self.peg: VarlenPEG | None = (
            VarlenPEG(dim, kernel_size=3) if self.use_block_peg else None
        )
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
        cos_q: Tensor | None = None,
        sin_q: Tensor | None = None,
        cos_k: Tensor | None = None,
        sin_k: Tensor | None = None,
        hw_q: Tensor | None = None,
        conv_meta_q: ConvMeta | None = None,
    ) -> Tensor:
        """Refine intermediate query tokens using downsampled endpoint K/V tokens.

        Shape:
            q: [L_mid, C_t] (fp16/fp32) -> [L_mid, C_t]
            kv: [L_kv, C_t] (fp16/fp32)
            cu_seqlens_q: [B+1] (int32)
            cu_seqlens_k: [B+1] (int32)
            cos_q, sin_q, cos_k, sin_k: RoPE2D outputs (fp16) | None
            hw_q: [B, 2] (int32) | None
        """
        if self.peg is not None and hw_q is not None:
            q = self.peg(q, cu_seqlens_q, hw_q, meta=conv_meta_q)
        if (
            cos_q is not None
            and sin_q is not None
            and cos_k is not None
            and sin_k is not None
        ):
            out = varlen_vision_sra_gqa(
                x=self.norm_q(q).to(torch.float16).contiguous(),
                x_sr=self.norm_kv(kv).to(torch.float16).contiguous(),
                w_q=self.cross_attn.q_proj.weight.to(torch.float16),
                w_kv=self.cross_attn.kv_proj.weight.to(torch.float16),
                w_out=self.cross_attn.out_proj.weight.to(torch.float16),
                cu_seqlens_q=cu_seqlens_q.contiguous(),
                cu_seqlens_k=cu_seqlens_k.contiguous(),
                cos_q=cos_q.to(torch.float16).contiguous(),
                sin_q=sin_q.to(torch.float16).contiguous(),
                cos_k=cos_k.to(torch.float16).contiguous(),
                sin_k=sin_k.to(torch.float16).contiguous(),
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                h_q=self.cross_attn.num_heads_q,
                h_kv=self.cross_attn.num_heads_kv,
            )
        else:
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
        use_rope_2d: bool = True,
        use_frame_embed: bool = True,
        kv_stride: int = 1,
        use_q_peg: bool = True,
    ) -> None:
        super().__init__()
        if depth <= 0:
            raise ValueError(f"depth must be positive, got {depth}.")
        if kv_stride not in (1, 2):
            raise ValueError(f"kv_stride must be 1 or 2, got {kv_stride}.")
        self.dim = int(dim)
        self.depth = int(depth)
        self.enable_t_embed = bool(enable_t_embed)
        self.use_rope_2d = bool(use_rope_2d)
        self.use_frame_embed = bool(use_frame_embed)
        self.kv_stride = int(kv_stride)
        self.use_q_peg = bool(use_q_peg)

        self.q_fuse = nn.Linear(3 * self.dim, self.dim, bias=False)
        self.t_embed = TimeEmbedding(self.dim) if self.enable_t_embed else None
        self.q_peg: VarlenPEG | None = (
            VarlenPEG(self.dim, kernel_size=3) if self.use_q_peg else None
        )
        self.rope_2d: RoPE2D | None = RoPE2D(head_dim=64) if self.use_rope_2d else None
        self.frame_emb: nn.Embedding | None = (
            nn.Embedding(2, self.dim) if self.use_frame_embed else None
        )
        self.kv_down = VarlenConv2d(
            self.dim, self.dim, kernel_size=3, stride=self.kv_stride, dtype=torch.float32
        )
        self.blocks = nn.ModuleList(
            [
                _VarlenCrossBlock(
                    dim=self.dim,
                    num_heads_q=num_heads_q,
                    num_heads_kv=num_heads_kv,
                    mlp_ratio=mlp_ratio,
                    use_block_peg=(idx % 2 == 1),
                )
                for idx in range(self.depth)
            ]
        )
        self.has_any_block_peg = any(block.use_block_peg for block in self.blocks)
        self.norm_out = VarlenRMSNorm(self.dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize learned temporal frame embeddings."""
        if self.frame_emb is not None:
            nn.init.trunc_normal_(self.frame_emb.weight, std=0.02)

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
        coords_q: Tensor | None = None,
        coords_kv: Tensor | None = None,
        kv_frame_id: Tensor | None = None,
        hw_mid_tr: Tensor | None = None,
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
            coords_q: [L_mid, 2] (fp32) | None
            coords_kv: [L_kv, 2] (fp32) | None
            kv_frame_id: [L_kv] (int64) | None
            hw_mid_tr: [B, 2] (int32) | None
            returns: f_mid: [L_mid, C_t] (same dtype as f_all)
        """
        l_mid = idx_tr_t.shape[0]
        if f_all.shape[0] == 0 or l_mid == 0:
            return f_all.new_empty((l_mid, self.dim))

        # Build query tokens with directional motion contrast (f_t1 - f_t).
        f_t = f_all.index_select(0, idx_tr_t)
        f_t1 = f_all.index_select(0, idx_tr_t1)
        q = self.q_fuse(torch.cat([f_t, f_t1, f_t1 - f_t], dim=-1))

        if self.t_embed is not None and t_vals is not None and batch_id_tr_mid is not None:
            t_emb = self.t_embed(t_vals).to(q.dtype).index_select(0, batch_id_tr_mid)
            q = q + t_emb

        conv_meta_q: ConvMeta | None = None
        if hw_mid_tr is not None and (self.q_peg is not None or self.has_any_block_peg):
            conv_meta_q = build_meta(cu_mid_tr, hw_mid_tr, stride=1)

        if self.q_peg is not None and hw_mid_tr is not None:
            q = self.q_peg(q, cu_mid_tr, hw_mid_tr, meta=conv_meta_q)

        # Downsample K/V spatially; striding cu_kv by 2 pairs (t, t+1) zero-copy.
        kv_tokens, cu_kv, _ = self.kv_down(f_all, cu_tr, hw_tr)
        kv_tokens = kv_tokens.to(q.dtype)
        if self.frame_emb is not None and kv_frame_id is not None:
            kv_tokens = kv_tokens + self.frame_emb(kv_frame_id).to(kv_tokens.dtype)
        cu_k = cu_kv[::2]

        cos_q: Tensor | None = None
        sin_q: Tensor | None = None
        cos_k: Tensor | None = None
        sin_k: Tensor | None = None
        if self.rope_2d is not None and coords_q is not None and coords_kv is not None:
            cos_q, sin_q = self.rope_2d(coords_q, dtype=torch.float16)
            cos_k, sin_k = self.rope_2d(coords_kv, dtype=torch.float16)

        for block in self.blocks:
            q = block(
                q,
                kv_tokens,
                cu_seqlens_q=cu_mid_tr,
                cu_seqlens_k=cu_k,
                max_seqlen_q=max_seqlen_tr,
                max_seqlen_k=max_seqlen_kv,
                cos_q=cos_q,
                sin_q=sin_q,
                cos_k=cos_k,
                sin_k=sin_k,
                hw_q=hw_mid_tr,
                conv_meta_q=conv_meta_q,
            )
        return self.norm_out(q)
