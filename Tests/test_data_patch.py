"""Unit tests for varlen patch round-trip packing and VarlenSTVSRCollator."""

from __future__ import annotations

import pytest
import torch

try:
    from varlen_convolution import images_to_varlen_patches, varlen_patches_to_images

    HAS_VARLEN_CONV = True
except ImportError:
    images_to_varlen_patches = None  # type: ignore[assignment]
    varlen_patches_to_images = None  # type: ignore[assignment]
    HAS_VARLEN_CONV = False

from LiveST.Data.collator import VarlenSTVSRBatch, VarlenSTVSRCollator
from LiveST.Data.dataset import TokenBudgetBatchSampler

requires_cuda_kernels = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_VARLEN_CONV),
    reason="Requires CUDA GPU and varlen_convolution kernel package.",
)


def _make_triplet(h: int, w: int, seed: int = 0) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {
        "im1": torch.randint(0, 256, (3, h, w), dtype=torch.uint8, generator=gen),
        "im2": torch.randint(0, 256, (3, h, w), dtype=torch.uint8, generator=gen),
        "im3": torch.randint(0, 256, (3, h, w), dtype=torch.uint8, generator=gen),
    }


@requires_cuda_kernels
def test_patch_round_trip_even_and_odd_sizes() -> None:
    """Verify images_to_varlen_patches <-> varlen_patches_to_images round-trip exactness."""
    imgs = [
        torch.rand(3, 64, 96, device="cuda", dtype=torch.float32),
        torch.rand(3, 50, 74, device="cuda", dtype=torch.float32),
    ]
    tokens, cu, hw, orig_hw = images_to_varlen_patches(imgs, patch_size=4, dtype=torch.float32)
    assert tokens.shape[1] == 48
    assert cu.shape == (3,)
    assert hw.shape == (2, 2)

    restored = varlen_patches_to_images(tokens, cu, hw, patch_size=4, orig_hw=orig_hw)
    assert len(restored) == 2
    for orig, rec in zip(imgs, restored):
        assert rec.shape == orig.shape
        max_err = float((orig - rec).abs().max().item())
        assert max_err < 1e-5, f"Patch round-trip mismatch: max_err={max_err}"


@requires_cuda_kernels
def test_patch_round_trip_fp16_quantization() -> None:
    """Verify FP16 round-trip stays within tight quantization tolerance."""
    imgs = [
        torch.rand(3, 128, 128, device="cuda", dtype=torch.float32),
        torch.rand(3, 192, 256, device="cuda", dtype=torch.float32),
    ]
    tokens, cu, hw, orig_hw = images_to_varlen_patches(imgs, patch_size=4, dtype=torch.float16)
    restored = varlen_patches_to_images(tokens.float(), cu, hw, patch_size=4, orig_hw=orig_hw)
    for orig, rec in zip(imgs, restored):
        max_err = float((orig - rec).abs().max().item())
        assert max_err <= 2e-3, f"FP16 round-trip exceeded tolerance: max_err={max_err}"


@requires_cuda_kernels
@pytest.mark.parametrize("track,crop_a,crop_b", [("A", (128, 128), (192, 192)), ("B", (128, 128), (192, 192))])
def test_collator_varlen_multi_crop_metadata(
    track: str,
    crop_a: tuple[int, int],
    crop_b: tuple[int, int],
) -> None:
    """Verify VarlenSTVSRCollator builds consistent 2B/3B indices and metadata."""
    collator = VarlenSTVSRCollator(
        track=track,
        patch_size=4,
        dtype=torch.float16,
        include_gt=True,
        interp_kv_stride=1,
    )
    samples = [_make_triplet(*crop_a, seed=1), _make_triplet(*crop_b, seed=2)]
    batch = collator(samples)

    assert isinstance(batch, VarlenSTVSRBatch)
    assert batch.x_lr.shape[1] == 48
    assert batch.bicubic_3b.shape[1] == 48
    assert batch.cu_lr.shape == (5,)
    assert batch.cu_3b_stem.shape == (7,)
    assert batch.cu_tr.shape == (5,)
    assert batch.cu_mid_tr.shape == (3,)
    assert batch.cu_3b_tr.shape == (7,)
    assert batch.cu_hr_b.shape == (3,)
    assert batch.gt_t is not None and batch.gt_mid is not None and batch.gt_t1 is not None
    assert batch.gt_lr_mid is not None and batch.cu_lr_mid is not None

    # Verify interleaved t/t1 gather lengths match midpoint lengths.
    assert batch.idx_lr_t.numel() == batch.idx_lr_t1.numel() == batch.gt_lr_mid.shape[0]
    assert batch.idx_tr_t.numel() == batch.idx_tr_t1.numel() == int(batch.cu_mid_tr[-1].item())
    assert batch.idx_hr_t.numel() == batch.idx_hr_t1.numel() == batch.gt_mid.shape[0]
    assert batch.bicubic_3b.shape[0] == batch.l_hr_2b + batch.gt_mid.shape[0]
    assert batch.max_seqlen_tr > 0
    assert batch.max_seqlen_kv > 0
    assert batch.max_seqlen_dec_mid > 0

    # Verify Round 10 zero-sync midpoint metadata and interp_kv_stride=1 coordinates.
    l_tr_2b = int(batch.cu_tr[-1].item())
    assert batch.l_tr_2b == l_tr_2b
    assert batch.tr_frame_id is not None
    assert batch.tr_frame_id.shape == (l_tr_2b,)
    assert batch.tr_frame_id.dtype == torch.int64
    assert set(batch.tr_frame_id.unique().tolist()) == {0, 1}
    assert batch.l_dec_2b > 0
    assert batch.cu_dec_mid is not None and batch.cu_dec_mid.shape == (3,)
    assert batch.hw_dec_mid is not None and batch.hw_dec_mid.shape == (2, 2)
    assert batch.coords_kv is not None
    assert batch.coords_kv.shape == (l_tr_2b, 2)
    assert batch.coords_kv.dtype == torch.float32
    assert batch.coords_tr is not None
    assert torch.allclose(batch.coords_kv, batch.coords_tr, atol=0.0)


@requires_cuda_kernels
def test_collator_inference_mode_without_gt() -> None:
    """Verify collator accepts LR-only pairs with no ground truth tensors."""
    collator = VarlenSTVSRCollator(track="A", patch_size=4, dtype=torch.float16, include_gt=False)
    sample = {
        "lr_t": torch.rand(3, 45, 80, dtype=torch.float32),
        "lr_t1": torch.rand(3, 45, 80, dtype=torch.float32),
    }
    batch = collator([sample])
    assert batch.gt_t is None
    assert batch.gt_mid is None
    assert batch.gt_t1 is None
    assert batch.gt_lr_mid is None
    assert batch.cu_lr_mid is None
    assert batch.orig_hr_hw.tolist() == [[180, 320]]


def test_token_budget_sampler_shard_locality_and_coverage() -> None:
    """Verify shard_window=1 keeps every batch inside a single shard and covers all samples."""
    offsets = [0, 20, 40, 60]
    sampler = TokenBudgetBatchSampler(
        num_samples=60,
        crop_sizes=[(128, 128)],
        token_budget=512,
        track="A",
        patch_size=4,
        seed=42,
        shuffle=True,
        drop_last=False,
        shard_offsets=offsets,
        shard_window=1,
    )

    batches = list(sampler)
    assert len(batches) > 0

    def _shard_of(idx: int) -> int:
        for shard_idx in range(len(offsets) - 1):
            if offsets[shard_idx] <= idx < offsets[shard_idx + 1]:
                return shard_idx
        raise AssertionError(f"Index {idx} out of bounds for offsets {offsets}.")

    seen: list[int] = []
    for batch in batches:
        shard_ids = {_shard_of(sample_idx) for sample_idx, _ in batch}
        assert len(shard_ids) == 1, f"Batch crossed shard boundaries: {shard_ids}"
        seen.extend(sample_idx for sample_idx, _ in batch)

    assert sorted(seen) == list(range(60))


def test_token_budget_sampler_set_epoch_preserves_cursor_on_resume() -> None:
    """Verify set_epoch preserves cursor when re-entering the same epoch and resets on next."""
    sampler = TokenBudgetBatchSampler(
        num_samples=60,
        crop_sizes=[(128, 128)],
        token_budget=512,
        track="A",
        patch_size=4,
        seed=42,
        shard_offsets=[0, 20, 40, 60],
        shard_window=1,
    )
    sampler.load_state_dict({"epoch": 2, "cursor": 4})

    sampler.set_epoch(2)
    assert sampler.epoch == 2
    assert sampler.cursor == 4

    sampler.set_epoch(3)
    assert sampler.epoch == 3
    assert sampler.cursor == 0
