"""Core normalization, MLP, time embedding, and positional encoding modules."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from varlen_convolution import ConvMeta, VarlenConv2d

if TYPE_CHECKING:
    from torch import Tensor


def _round_up_16(value: float) -> int:
    """Round a positive scalar up to the nearest multiple of 16."""
    return max(16, int(math.ceil(value / 16.0)) * 16)


class VarlenRMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with FP32 variance accumulation."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: Tensor) -> Tensor:
        """Normalize packed tokens.

        Shape:
            x: [L, D] (fp16/fp32) -> [L, D] (same dtype as x)
        """
        if x.shape[0] == 0:
            return x
        orig_dtype = x.dtype
        x32 = x.float()
        rstd = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x32 * rstd).to(orig_dtype) * self.weight.to(orig_dtype)


class SwiGLUMLP(nn.Module):
    """Bias-free (optional) SwiGLU feed-forward network for packed varlen tokens."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        self.dim = int(dim)
        self.hidden_dim = (
            _round_up_16(self.dim * 8.0 / 3.0) if hidden_dim is None else int(hidden_dim)
        )
        self.gate_up = nn.Linear(self.dim, 2 * self.hidden_dim, bias=bias)
        self.down = nn.Linear(self.hidden_dim, self.dim, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        """Apply SwiGLU MLP.

        Shape:
            x: [L, D] (fp16/fp32) -> [L, D] (same dtype as x)
        """
        if x.shape[0] == 0:
            return x
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class TimeEmbedding(nn.Module):
    """Sinusoidal temporal embedding computed in FP32 followed by a 2-layer MLP."""

    def __init__(self, dim: int, num_freqs: int = 32) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        if num_freqs <= 0:
            raise ValueError(f"num_freqs must be positive, got {num_freqs}.")
        self.dim = int(dim)
        self.num_freqs = int(num_freqs)

        denom = max(self.num_freqs - 1, 1)
        freqs = torch.exp(-math.log(10000.0) * torch.arange(self.num_freqs, dtype=torch.float32) / denom)
        self.register_buffer("freqs", freqs, persistent=False)

        self.mlp = nn.Sequential(
            nn.Linear(2 * self.num_freqs, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, self.dim),
        )

    def forward(self, t: Tensor) -> Tensor:
        """Encode scalar interpolation timestamps into feature embeddings.

        Shape:
            t: [B] or [B, 1] (fp32/fp16) -> emb: [B, dim] (fp16/fp32 matching MLP dtype)
        """
        t32 = t.float().reshape(-1, 1)
        if t32.shape[0] == 0:
            return self.mlp[0].weight.new_empty((0, self.dim))
        angles = t32 * self.freqs.to(device=t32.device, dtype=torch.float32).unsqueeze(0)
        sinusoid = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        mlp_dtype = self.mlp[0].weight.dtype
        return self.mlp(sinusoid.to(mlp_dtype))


class VarlenPEG(nn.Module):
    """Conditional Positional Encoding Generator via residual 2D varlen convolution."""

    def __init__(self, dim: int, kernel_size: int = 3) -> None:
        super().__init__()
        if dim <= 0 or dim % 16 != 0:
            raise ValueError(f"dim must be a positive multiple of 16, got {dim}.")
        if kernel_size not in (3, 5):
            raise ValueError(f"kernel_size must be 3 or 5, got {kernel_size}.")
        self.dim = int(dim)
        self.kernel_size = int(kernel_size)
        self.conv = VarlenConv2d(
            self.dim,
            self.dim,
            kernel_size=self.kernel_size,
            stride=1,
            dtype=torch.float32,
        )

    def forward(
        self,
        x: Tensor,
        cu_seqlens: Tensor,
        grid_hw: Tensor,
        meta: ConvMeta | None = None,
    ) -> Tensor:
        """Add local spatial positional bias to packed feature tokens.

        Shape:
            x: [L, D] (fp16/fp32) -> [L, D] (same dtype as x)
            cu_seqlens: [B+1] (int32)
            grid_hw: [B, 2] (int32)
        """
        if x.shape[0] == 0:
            return x
        y, _, _ = self.conv(x, cu_seqlens, grid_hw, meta=meta)
        return x + y.to(x.dtype)
