"""Varlen STVSR batch container, collator, and async GPU prefetcher."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Iterator, Literal, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

try:
    from varlen_convolution import images_to_varlen_patches
except ImportError:
    images_to_varlen_patches = None  # type: ignore[assignment]


@dataclass
class VarlenSTVSRBatch:
    """Packed variable-length 2-frame STVSR batch with zero-sync precomputed indices.

    All index tensors (`idx_*`, `cu_*`, `hw_*`, `batch_id_*`) and scalar `max_seqlen_*`
    values are computed outside `nn.Module.forward` to stay `torch.compile`-friendly.
    """

    # Input LR patches (2B interleaved: [pair0_t, pair0_t1, ...]) and bicubic base (3B: [2B, B mid]).
    x_lr: Tensor
    bicubic_3b: Tensor

    # LR / Stem metadata (2B endpoints & 3B packed).
    cu_lr: Tensor
    hw_lr: Tensor
    orig_lr_hw: Tensor
    idx_lr_t: Tensor
    idx_lr_t1: Tensor
    cu_3b_stem: Tensor
    hw_3b_stem: Tensor
    hw_mid_lr: Tensor

    # Trunk metadata (2B endpoints, B midpoints, 3B packed).
    cu_tr: Tensor
    hw_tr: Tensor
    idx_tr_t: Tensor
    idx_tr_t1: Tensor
    cu_mid_tr: Tensor
    hw_mid_tr: Tensor
    cu_3b_tr: Tensor
    hw_3b_tr: Tensor

    # HR patch metadata (B per-sample and 3B packed).
    cu_hr_b: Tensor
    hw_hr_b: Tensor
    orig_hr_hw: Tensor
    target_hr_hw_3b: Tensor
    idx_hr_t: Tensor
    idx_hr_t1: Tensor
    l_hr_2b: int

    # Temporal conditioning and attention max sequence lengths.
    t_vals: Tensor
    t_per_tok_stem: Tensor
    batch_id_tr_mid: Tensor
    max_seqlen_tr: int
    max_seqlen_kv: int
    max_seqlen_dec_mid: int

    # Optional ground-truth patch tensors (None during inference).
    gt_t: Tensor | None = None
    gt_mid: Tensor | None = None
    gt_t1: Tensor | None = None
    gt_lr_mid: Tensor | None = None
    cu_lr_mid: Tensor | None = None

    # Precomputed 2D RoPE coordinates and KV frame IDs (zero-sync CPU metadata).
    coords_tr: Tensor | None = None
    coords_mid_tr: Tensor | None = None
    coords_kv: Tensor | None = None
    kv_frame_id: Tensor | None = None

    # Endpoint frame IDs, token counts, decoder midpoint grid, and HR temporal conditioning.
    tr_frame_id: Tensor | None = None
    l_tr_2b: int = 0
    l_dec_2b: int = 0
    cu_dec_mid: Tensor | None = None
    hw_dec_mid: Tensor | None = None
    t_per_tok_hr: Tensor | None = None

    # Precomputed CPU metadata tuples to avoid CUDA syncs inside Edge/FFT losses.
    cu_hr_b_list: tuple[int, ...] | None = None
    hw_hr_b_list: tuple[tuple[int, int], ...] | None = None

    def to(self, device: torch.device | str, non_blocking: bool = False) -> VarlenSTVSRBatch:
        """Move all tensor fields in the batch to `device`."""
        kwargs: dict[str, Any] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if isinstance(val, Tensor):
                kwargs[f.name] = val.to(device=device, non_blocking=non_blocking)
            else:
                kwargs[f.name] = val
        return VarlenSTVSRBatch(**kwargs)

    def pin_memory(self) -> VarlenSTVSRBatch:
        """Pin all CPU tensor fields for fast asynchronous H2D transfer."""
        kwargs: dict[str, Any] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if isinstance(val, Tensor) and val.device.type == "cpu":
                kwargs[f.name] = val.pin_memory()
            else:
                kwargs[f.name] = val
        return VarlenSTVSRBatch(**kwargs)


# --- Geometry & Index Helpers ---


def _build_interleaved_pair_indices(lengths_2b: Sequence[int]) -> tuple[Tensor, Tensor]:
    """Build flat gather indices splitting interleaved `[pair0_t, pair0_t1, ...]` sequences.

    Each pair is expected to share the same spatial token count (`lengths_2b[2i] == lengths_2b[2i+1]`).
    """
    idx_t_chunks: list[Tensor] = []
    idx_t1_chunks: list[Tensor] = []
    offset = 0
    num_pairs = len(lengths_2b) // 2
    for i in range(num_pairs):
        len_t = int(lengths_2b[2 * i])
        len_t1 = int(lengths_2b[2 * i + 1])
        if len_t != len_t1:
            raise ValueError(
                f"Paired frames must have equal token length; got {len_t} and {len_t1} for pair {i}."
            )
        idx_t_chunks.append(torch.arange(offset, offset + len_t, dtype=torch.int64))
        idx_t1_chunks.append(torch.arange(offset + len_t, offset + len_t + len_t1, dtype=torch.int64))
        offset += len_t + len_t1

    if not idx_t_chunks:
        empty = torch.empty((0,), dtype=torch.int64)
        return empty, empty
    return torch.cat(idx_t_chunks, dim=0), torch.cat(idx_t1_chunks, dim=0)


def _cu_from_lengths(lengths: Sequence[int]) -> Tensor:
    """Construct int32 cumulative sequence lengths starting with 0."""
    cu = [0]
    total = 0
    for length in lengths:
        total += int(length)
        cu.append(total)
    return torch.tensor(cu, dtype=torch.int32)


def _to_float_rgb(img: Tensor) -> Tensor:
    """Convert a `(3, H, W)` uint8 or float image tensor to float32 in `[0, 1]`."""
    if img.ndim != 3 or img.shape[0] != 3:
        raise ValueError(f"Expected RGB image tensor of shape (3, H, W), got {tuple(img.shape)}.")
    if img.dtype == torch.uint8:
        return img.to(dtype=torch.float32) / 255.0
    return img.to(dtype=torch.float32).clamp(0.0, 1.0)


def _bicubic_resize(img: Tensor, target_hw: tuple[int, int], antialias: bool) -> Tensor:
    """Resize a `(3, H, W)` float32 RGB tensor via bicubic interpolation."""
    resized = F.interpolate(
        img.unsqueeze(0),
        size=target_hw,
        mode="bicubic",
        align_corners=False,
        antialias=antialias,
    )
    return resized.squeeze(0).clamp(0.0, 1.0)


def _compute_trunk_hw(hw_lr_patch: tuple[int, int], track: Literal["A", "B"]) -> tuple[int, int]:
    """Compute trunk patch-grid `(H_tr, W_tr)` from LR patch-grid `(H_lr_p, W_lr_p)`."""
    h_p, w_p = hw_lr_patch
    if track == "A":
        return h_p, w_p
    # Track B uses stride=2, kernel=3, padding=1 -> ceil(h/2).
    return (h_p + 1) // 2, (w_p + 1) // 2


def _build_grid_coords_2d(h: int, w: int, scale: float = 1.0) -> Tensor:
    """Build row-major `[h * w, 2]` float32 `(y, x)` coordinates on a 2D patch grid."""
    ys = torch.arange(h, dtype=torch.float32) * scale
    xs = torch.arange(w, dtype=torch.float32) * scale
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((gy, gx), dim=-1).reshape(h * w, 2).contiguous()


# --- Collator & GPU Prefetcher ---


class VarlenSTVSRCollator:
    """Collate variable-size RGB frame pairs/triplets into a packed `VarlenSTVSRBatch`.

    Each input sample dict supports:
      - Training/eval from HR triplets: `{"im1": (3,H,W), "im2": (3,H,W), "im3": (3,H,W), "t": float}`
        (LR frames are synthesized with antialiased bicubic downsampling).
      - Inference from pre-existing LR pairs: `{"lr_t": (3,h,w), "lr_t1": (3,h,w), "t": float}`
        (no ground-truth tensors attached).
    """

    def __init__(
        self,
        track: Literal["A", "B"] = "A",
        patch_size: int = 4,
        dtype: torch.dtype = torch.float16,
        pad_mode: Literal["zero", "replicate"] = "zero",
        include_gt: bool = True,
        interp_kv_stride: int = 1,
    ) -> None:
        if track not in ("A", "B"):
            raise ValueError(f"track must be 'A' or 'B', got {track!r}.")
        if interp_kv_stride not in (1, 2):
            raise ValueError(f"interp_kv_stride must be 1 or 2, got {interp_kv_stride!r}.")
        self.track = track
        self.scale = 4 if track == "A" else 2
        self.patch_size = int(patch_size)
        self.dtype = dtype
        self.pad_mode = pad_mode
        self.include_gt = bool(include_gt)
        self.interp_kv_stride = int(interp_kv_stride)

    def __call__(self, samples: Sequence[dict[str, Any]]) -> VarlenSTVSRBatch:
        if images_to_varlen_patches is None:
            raise ImportError(
                "varlen_convolution is required for VarlenSTVSRCollator; run Scripts/setup_env.py first."
            )
        if len(samples) == 0:
            raise ValueError("Cannot collate an empty batch of samples.")

        p = self.patch_size
        lr_2b_imgs: list[Tensor] = []
        bic_2b_imgs: list[Tensor] = []
        bic_mid_imgs: list[Tensor] = []
        gt_t_imgs: list[Tensor] = []
        gt_mid_imgs: list[Tensor] = []
        gt_t1_imgs: list[Tensor] = []
        gt_lr_mid_imgs: list[Tensor] = []
        t_list: list[float] = []

        has_gt = self.include_gt and all("im1" in s and "im2" in s and "im3" in s for s in samples)

        for sample in samples:
            t_val = float(sample.get("t", 0.5))
            t_list.append(t_val)

            if "im1" in sample and "im3" in sample:
                hr_t = _to_float_rgb(sample["im1"])
                hr_t1 = _to_float_rgb(sample["im3"])
                h_hr, w_hr = int(hr_t.shape[1]), int(hr_t.shape[2])
                lr_hw = (h_hr // self.scale, w_hr // self.scale)
                hr_hw = (h_hr, w_hr)

                if "lr_t" in sample and "lr_t1" in sample:
                    lr_t = _to_float_rgb(sample["lr_t"])
                    lr_t1 = _to_float_rgb(sample["lr_t1"])
                else:
                    lr_t = _bicubic_resize(hr_t, lr_hw, antialias=True)
                    lr_t1 = _bicubic_resize(hr_t1, lr_hw, antialias=True)

                if has_gt:
                    hr_mid = _to_float_rgb(sample["im2"])
                    gt_t_imgs.append(hr_t)
                    gt_mid_imgs.append(hr_mid)
                    gt_t1_imgs.append(hr_t1)
                    gt_lr_mid_imgs.append(_bicubic_resize(hr_mid, lr_hw, antialias=True))
            elif "lr_t" in sample and "lr_t1" in sample:
                lr_t = _to_float_rgb(sample["lr_t"])
                lr_t1 = _to_float_rgb(sample["lr_t1"])
                h_lr, w_lr = int(lr_t.shape[1]), int(lr_t.shape[2])
                hr_hw = (h_lr * self.scale, w_lr * self.scale)
            else:
                raise KeyError("Sample must provide either ('im1','im2','im3') or ('lr_t','lr_t1').")

            bic_t = _bicubic_resize(lr_t, hr_hw, antialias=False)
            bic_t1 = _bicubic_resize(lr_t1, hr_hw, antialias=False)
            bic_mid = (1.0 - t_val) * bic_t + t_val * bic_t1

            lr_2b_imgs.extend([lr_t, lr_t1])
            bic_2b_imgs.extend([bic_t, bic_t1])
            bic_mid_imgs.append(bic_mid)

        # Pack LR (2B interleaved) and bicubic HR base (3B = [2B endpoints, B midpoints]).
        x_lr, cu_lr, hw_lr, orig_lr_hw = images_to_varlen_patches(
            lr_2b_imgs, patch_size=p, pad_mode=self.pad_mode, dtype=self.dtype
        )
        bic_3b, cu_hr_3b, hw_hr_3b, orig_hr_3b = images_to_varlen_patches(
            bic_2b_imgs + bic_mid_imgs, patch_size=p, pad_mode=self.pad_mode, dtype=self.dtype
        )

        num_b = len(samples)
        num_2b = 2 * num_b

        # Per-sample LR / Stem patch lengths and midpoint metadata.
        lr_lens_2b = [int(hw_lr[i, 0]) * int(hw_lr[i, 1]) for i in range(num_2b)]
        lr_lens_mid = [lr_lens_2b[2 * i] for i in range(num_b)]
        idx_lr_t, idx_lr_t1 = _build_interleaved_pair_indices(lr_lens_2b)

        hw_mid_lr = hw_lr[0::2].clone().contiguous()
        hw_3b_stem = torch.cat([hw_lr, hw_mid_lr], dim=0).contiguous()
        cu_3b_stem = _cu_from_lengths(lr_lens_2b + lr_lens_mid)
        cu_lr_mid = _cu_from_lengths(lr_lens_mid)

        # Trunk metadata (Track A: s=1, Track B: s=2 -> ceil(h/2), ceil(w/2)).
        hw_tr_list: list[list[int]] = []
        tr_lens_2b: list[int] = []
        for i in range(num_2b):
            ht, wt = _compute_trunk_hw((int(hw_lr[i, 0]), int(hw_lr[i, 1])), self.track)
            hw_tr_list.append([ht, wt])
            tr_lens_2b.append(ht * wt)

        hw_tr = torch.tensor(hw_tr_list, dtype=torch.int32)
        cu_tr = _cu_from_lengths(tr_lens_2b)
        idx_tr_t, idx_tr_t1 = _build_interleaved_pair_indices(tr_lens_2b)

        hw_mid_tr = hw_tr[0::2].clone().contiguous()
        tr_lens_mid = [tr_lens_2b[2 * i] for i in range(num_b)]
        cu_mid_tr = _cu_from_lengths(tr_lens_mid)
        hw_3b_tr = torch.cat([hw_tr, hw_mid_tr], dim=0).contiguous()
        cu_3b_tr = _cu_from_lengths(tr_lens_2b + tr_lens_mid)

        # HR metadata (3B = [2B endpoints, B midpoints]).
        hr_lens_3b = [int(hw_hr_3b[i, 0]) * int(hw_hr_3b[i, 1]) for i in range(3 * num_b)]
        hr_lens_2b = hr_lens_3b[:num_2b]
        hr_lens_mid = hr_lens_3b[num_2b:]
        l_hr_2b = int(sum(hr_lens_2b))

        idx_hr_t, idx_hr_t1 = _build_interleaved_pair_indices(hr_lens_2b)
        hw_hr_b = hw_hr_3b[num_2b:].clone().contiguous()
        orig_hr_hw = orig_hr_3b[num_2b:].clone().contiguous()
        cu_hr_b = _cu_from_lengths(hr_lens_mid)
        cu_hr_b_list = tuple(int(v) for v in cu_hr_b.tolist())
        hw_hr_b_list = tuple((int(r[0]), int(r[1])) for r in hw_hr_b.tolist())

        # Temporal conditioning tensors (precomputed on CPU).
        t_vals = torch.tensor(t_list, dtype=torch.float32)
        t_stem_chunks = [
            torch.full((lr_lens_mid[i], 1), t_list[i], dtype=self.dtype) for i in range(num_b)
        ]
        t_per_tok_stem = torch.cat(t_stem_chunks, dim=0)

        batch_id_chunks = [
            torch.full((tr_lens_mid[i],), i, dtype=torch.int64) for i in range(num_b)
        ]
        batch_id_tr_mid = torch.cat(batch_id_chunks, dim=0)

        # Precomputed 2D RoPE coordinates and frame IDs (row-major, zero-sync CPU tensors).
        tr_frame_id = torch.cat(
            [torch.full((tr_lens_2b[i],), i % 2, dtype=torch.int64) for i in range(num_2b)],
            dim=0,
        ).contiguous()
        l_tr_2b = int(sum(tr_lens_2b))

        coords_tr = torch.cat(
            [_build_grid_coords_2d(ht, wt, scale=1.0) for ht, wt in hw_tr_list], dim=0
        ).contiguous()
        coords_mid_tr = torch.cat(
            [
                _build_grid_coords_2d(hw_tr_list[2 * i][0], hw_tr_list[2 * i][1], scale=1.0)
                for i in range(num_b)
            ],
            dim=0,
        ).contiguous()
        coords_kv_chunks: list[Tensor] = []
        kv_frame_id_chunks: list[Tensor] = []
        kv_lens_2b: list[int] = []
        coord_scale = 1.0 if self.interp_kv_stride == 1 else 2.0
        for i in range(num_2b):
            ht_i, wt_i = hw_tr_list[i]
            if self.interp_kv_stride == 1:
                hk, wk = ht_i, wt_i
            else:
                hk = (ht_i + 1) // 2
                wk = (wt_i + 1) // 2
            # Scale 2.0 aligns stride-2 KV coordinates with kernel centers (k=3, pad=1).
            coords_kv_chunks.append(_build_grid_coords_2d(hk, wk, scale=coord_scale))
            kv_frame_id_chunks.append(torch.full((hk * wk,), i % 2, dtype=torch.int64))
            kv_lens_2b.append(hk * wk)
        coords_kv = torch.cat(coords_kv_chunks, dim=0).contiguous()
        kv_frame_id = torch.cat(kv_frame_id_chunks, dim=0).contiguous()

        # HR per-token temporal conditioning and decoder mixer midpoint metadata.
        t_hr_chunks = [
            torch.full((hr_lens_mid[i], 1), t_list[i], dtype=self.dtype) for i in range(num_b)
        ]
        t_per_tok_hr = torch.cat(t_hr_chunks, dim=0)

        # Attention max sequence lengths (zero-sync Python ints).
        max_seqlen_tr = max(tr_lens_2b)
        kv_pair_lens = [kv_lens_2b[2 * i] + kv_lens_2b[2 * i + 1] for i in range(num_b)]
        max_seqlen_kv = max(kv_pair_lens)
        if self.track == "A":
            # Track A upsamples trunk x2 before decoder mixer.
            l_dec_2b = 4 * l_tr_2b
            dec_mid_lens = [4 * length for length in tr_lens_mid]
            hw_dec_mid = (hw_mid_tr * 2).contiguous()
            cu_dec_mid = _cu_from_lengths(dec_mid_lens)
            max_seqlen_dec_mid = max(dec_mid_lens)
        else:
            # Track B fuses at stem grid (90x160 for 720p).
            l_dec_2b = int(sum(lr_lens_2b))
            hw_dec_mid = hw_mid_lr.clone().contiguous()
            cu_dec_mid = _cu_from_lengths(lr_lens_mid)
            max_seqlen_dec_mid = max(lr_lens_mid)

        # Optional ground-truth patch tensors.
        gt_t = gt_mid = gt_t1 = gt_lr_mid = None
        if has_gt:
            gt_t, _, _, _ = images_to_varlen_patches(
                gt_t_imgs, patch_size=p, pad_mode=self.pad_mode, dtype=self.dtype
            )
            gt_mid, _, _, _ = images_to_varlen_patches(
                gt_mid_imgs, patch_size=p, pad_mode=self.pad_mode, dtype=self.dtype
            )
            gt_t1, _, _, _ = images_to_varlen_patches(
                gt_t1_imgs, patch_size=p, pad_mode=self.pad_mode, dtype=self.dtype
            )
            gt_lr_mid, _, _, _ = images_to_varlen_patches(
                gt_lr_mid_imgs, patch_size=p, pad_mode=self.pad_mode, dtype=self.dtype
            )

        return VarlenSTVSRBatch(
            x_lr=x_lr,
            bicubic_3b=bic_3b,
            cu_lr=cu_lr,
            hw_lr=hw_lr,
            orig_lr_hw=orig_lr_hw,
            idx_lr_t=idx_lr_t,
            idx_lr_t1=idx_lr_t1,
            cu_3b_stem=cu_3b_stem,
            hw_3b_stem=hw_3b_stem,
            hw_mid_lr=hw_mid_lr,
            cu_tr=cu_tr,
            hw_tr=hw_tr,
            idx_tr_t=idx_tr_t,
            idx_tr_t1=idx_tr_t1,
            cu_mid_tr=cu_mid_tr,
            hw_mid_tr=hw_mid_tr,
            cu_3b_tr=cu_3b_tr,
            hw_3b_tr=hw_3b_tr,
            cu_hr_b=cu_hr_b,
            hw_hr_b=hw_hr_b,
            orig_hr_hw=orig_hr_hw,
            target_hr_hw_3b=hw_hr_3b,
            idx_hr_t=idx_hr_t,
            idx_hr_t1=idx_hr_t1,
            l_hr_2b=l_hr_2b,
            t_vals=t_vals,
            t_per_tok_stem=t_per_tok_stem,
            batch_id_tr_mid=batch_id_tr_mid,
            max_seqlen_tr=max_seqlen_tr,
            max_seqlen_kv=max_seqlen_kv,
            max_seqlen_dec_mid=max_seqlen_dec_mid,
            gt_t=gt_t,
            gt_mid=gt_mid,
            gt_t1=gt_t1,
            gt_lr_mid=gt_lr_mid,
            cu_lr_mid=cu_lr_mid if has_gt else None,
            coords_tr=coords_tr,
            coords_mid_tr=coords_mid_tr,
            coords_kv=coords_kv,
            kv_frame_id=kv_frame_id,
            tr_frame_id=tr_frame_id,
            l_tr_2b=l_tr_2b,
            l_dec_2b=l_dec_2b,
            cu_dec_mid=cu_dec_mid,
            hw_dec_mid=hw_dec_mid,
            t_per_tok_hr=t_per_tok_hr,
            cu_hr_b_list=cu_hr_b_list,
            hw_hr_b_list=hw_hr_b_list,
        )


class VarlenGPUPrefetcher:
    """Overlap H2D transfer of `VarlenSTVSRBatch` objects using a dedicated CUDA stream."""

    def __init__(
        self,
        loader: Any,
        device: torch.device | str = "cuda",
        pin_memory: bool = True,
    ) -> None:
        self.loader = loader
        self.device = torch.device(device)
        self.use_cuda_stream = self.device.type == "cuda" and torch.cuda.is_available()
        self.pin_memory = bool(pin_memory) and self.use_cuda_stream
        self.stream = torch.cuda.Stream(device=self.device) if self.use_cuda_stream else None

    def __len__(self) -> int:
        return len(self.loader)

    def _transfer(self, batch: VarlenSTVSRBatch) -> VarlenSTVSRBatch:
        if self.pin_memory:
            batch = batch.pin_memory()
        if self.use_cuda_stream and self.stream is not None:
            with torch.cuda.stream(self.stream):
                return batch.to(self.device, non_blocking=True)
        return batch.to(self.device, non_blocking=False)

    def __iter__(self) -> Iterator[VarlenSTVSRBatch]:
        if not self.use_cuda_stream or self.stream is None:
            for batch in self.loader:
                yield self._transfer(batch)
            return

        loader_iter = iter(self.loader)
        try:
            next_raw = next(loader_iter)
        except StopIteration:
            return

        next_batch = self._transfer(next_raw)
        while True:
            current_stream = torch.cuda.current_stream(device=self.device)
            current_stream.wait_stream(self.stream)
            batch = next_batch

            try:
                next_raw = next(loader_iter)
            except StopIteration:
                yield batch
                break

            next_batch = self._transfer(next_raw)
            yield batch
