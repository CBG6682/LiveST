"""Unit tests for LiteST-K varlen batch parity, shapes, gradient flow, and B=1."""

from __future__ import annotations

import pytest
import torch

from LiveST.Data.collator import VarlenSTVSRCollator
from LiveST.Modules.losses import LiteSTKLoss
from LiveST.Utils.config import ModelConfig, TrainConfig

try:
    import varlen_convolution  # noqa: F401
    import varlen_transformer  # noqa: F401
    import vision_deltanet  # noqa: F401

    from LiveST.Models.litest_k import LiteSTK, build_litest_k

    HAS_ALL_KERNELS = True
except ImportError:
    LiteSTK = None  # type: ignore[assignment,misc]
    build_litest_k = None  # type: ignore[assignment]
    HAS_ALL_KERNELS = False

requires_cuda_kernels = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_ALL_KERNELS),
    reason="Requires CUDA GPU and all 4 custom kernel packages.",
)


def _tiny_cfg(
    track: str = "A",
    decoder_mixer: str = "gdn_bidir",
    decoder_mixer_depth: int = 2,
    use_aux_enc_head: bool = False,
) -> ModelConfig:
    return ModelConfig(
        track=track,
        model_size="tiny",
        c0=64,
        c_t=128,
        l_trunk=2,
        l_interp=1,
        num_heads_q=2,
        num_heads_kv=2,
        decoder_mixer=decoder_mixer,
        decoder_mixer_depth=decoder_mixer_depth,
        use_rope_2d=True,
        use_frame_embed=True,
        use_gated_mid_skip=True,
        use_trunk_pair_attn=True,
        interp_kv_stride=1,
        use_gated_mid_bicubic=True,
        use_aux_enc_head=use_aux_enc_head,
    )


def _make_triplet(h: int, w: int, seed: int = 0) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {
        "im1": torch.randint(0, 256, (3, h, w), dtype=torch.uint8, generator=gen),
        "im2": torch.randint(0, 256, (3, h, w), dtype=torch.uint8, generator=gen),
        "im3": torch.randint(0, 256, (3, h, w), dtype=torch.uint8, generator=gen),
    }


@requires_cuda_kernels
@pytest.mark.parametrize("track", ["A", "B"])
def test_varlen_batch_parity_two_crops(track: str) -> None:
    """Packed 2-crop varlen batch output must match running each sample individually (FP16)."""
    torch.manual_seed(42)
    model = (
        build_litest_k(_tiny_cfg(track=track, decoder_mixer="gdn_bidir", decoder_mixer_depth=2))
        .cuda()
        .eval()
    )
    collator = VarlenSTVSRCollator(
        track=track,
        patch_size=4,
        dtype=torch.float16,
        include_gt=True,
        interp_kv_stride=1,
    )

    s1 = _make_triplet(128, 128, seed=10)
    s2 = _make_triplet(192, 192, seed=20)

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        b_packed = collator([s1, s2]).to("cuda")
        out_packed = model(b_packed)

        out_1 = model(collator([s1]).to("cuda"))
        out_2 = model(collator([s2]).to("cuda"))

    # Verify precomputed 2D RoPE coordinates, trunk frame IDs, and KV frame IDs (stride=1).
    l_tr = int(b_packed.cu_tr[-1].item())
    l_mid = int(b_packed.cu_mid_tr[-1].item())
    l_kv = sum(int(h) * int(w) for h, w in b_packed.hw_tr.tolist())
    assert b_packed.coords_tr is not None
    assert b_packed.coords_mid_tr is not None
    assert b_packed.coords_kv is not None
    assert b_packed.kv_frame_id is not None
    assert b_packed.tr_frame_id is not None
    assert b_packed.tr_frame_id.shape == (l_tr,)
    assert b_packed.tr_frame_id.dtype == torch.int64
    assert set(b_packed.tr_frame_id.unique().tolist()).issubset({0, 1})
    assert b_packed.coords_tr.shape == (l_tr, 2)
    assert b_packed.coords_tr.dtype == torch.float32
    assert b_packed.coords_mid_tr.shape == (l_mid, 2)
    assert b_packed.coords_mid_tr.dtype == torch.float32
    assert b_packed.coords_kv.shape == (l_kv, 2)
    assert b_packed.coords_kv.dtype == torch.float32
    assert b_packed.kv_frame_id.shape == (l_kv,)
    assert b_packed.kv_frame_id.dtype == torch.int64
    assert set(b_packed.kv_frame_id.unique().tolist()).issubset({0, 1})

    n1 = int(b_packed.cu_hr_b[1].item())
    for name in ("pred_t", "pred_mid", "pred_t1"):
        packed_val = getattr(out_packed, name).float()
        single_val = torch.cat([getattr(out_1, name).float(), getattr(out_2, name).float()], dim=0)
        assert packed_val.shape == single_val.shape
        assert torch.isfinite(packed_val).all(), f"Non-finite values in {name}"
        max_diff = float((packed_val - single_val).abs().max().item())
        mean_diff = float((packed_val - single_val).abs().mean().item())
        assert mean_diff < 5e-3, f"Parity mean diff too large for {name}: {mean_diff:.6f}"
        assert max_diff < 5e-2, f"Parity max diff too large for {name}: {max_diff:.6f}"

    assert int(out_packed.pred_mid[:n1].shape[0]) == out_1.pred_mid.shape[0]


@requires_cuda_kernels
@pytest.mark.parametrize("track", ["A", "B"])
@pytest.mark.parametrize("use_aux_enc_head", [False, True])
def test_gradient_flow_no_nan_inf(track: str, use_aux_enc_head: bool) -> None:
    """Forward + backward in FP16 must produce finite gradients across learnable parameters."""
    torch.manual_seed(7)
    model = (
        build_litest_k(
            _tiny_cfg(
                track=track,
                decoder_mixer="gdn_bidir",
                decoder_mixer_depth=2,
                use_aux_enc_head=use_aux_enc_head,
            )
        )
        .cuda()
        .train()
    )
    train_cfg = TrainConfig(w_aux_enc=0.02 if use_aux_enc_head else 0.0)
    criterion = LiteSTKLoss(train_cfg).cuda()
    collator = VarlenSTVSRCollator(
        track=track,
        patch_size=4,
        dtype=torch.float16,
        include_gt=True,
        interp_kv_stride=1,
    )

    batch = collator([_make_triplet(128, 128, seed=3), _make_triplet(128, 160, seed=4)]).to("cuda")
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out = model(batch)
        loss, logs = criterion(out, batch, stage=2)

    assert torch.isfinite(loss), f"Non-finite loss: {logs}"
    if use_aux_enc_head:
        assert out.aux_lr_enc is not None
    else:
        assert out.aux_lr_enc is None
    loss.backward()

    grad_names: set[str] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None, f"Missing gradient for parameter: {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for parameter: {name}"
        grad_names.add(name)
    assert len(grad_names) > 0
    for expected in (
        "trunk.frame_emb.weight",
        "interpolator.frame_emb.weight",
        "decoder.mid_bic_conv.weight",
        "decoder.mixers.0.mixer.mlp_W_gate_up.weight",
        "decoder.refine2.weight",
        "mid_skip_gate.weight",
        "mid_skip_gate.bias",
    ):
        assert expected in grad_names, f"Expected parameter missing from grad check: {expected}"
    if use_aux_enc_head:
        assert any(n.startswith("aux_enc_head.") for n in grad_names)
    else:
        assert not any(n.startswith("aux_enc_head.") for n in grad_names)
    assert any(n.startswith("decoder.mixers.0.") for n in grad_names)
    assert any(n.startswith("decoder.mixers.1.") for n in grad_names)


@requires_cuda_kernels
@pytest.mark.parametrize("track", ["A", "B"])
def test_full_720p_single_sample_and_trunk_grid(track: str) -> None:
    """Verify B=1 full 720x1280 output and shared 45x80 trunk grid for both tracks."""
    model = build_litest_k(_tiny_cfg(track=track, decoder_mixer="none")).cuda().eval()
    collator = VarlenSTVSRCollator(
        track=track,
        patch_size=4,
        dtype=torch.float16,
        include_gt=False,
        interp_kv_stride=1,
    )

    h_lr, w_lr = (180, 320) if track == "A" else (360, 640)
    sample = {
        "lr_t": torch.rand(3, h_lr, w_lr, dtype=torch.float32),
        "lr_t1": torch.rand(3, h_lr, w_lr, dtype=torch.float32),
    }
    batch = collator([sample]).to("cuda")

    # Shared trunk grid must be 45x80 (3,600 tokens per frame) for both Track A and B.
    assert batch.hw_tr.tolist() == [[45, 80], [45, 80]]
    assert batch.hw_mid_tr.tolist() == [[45, 80]]
    assert batch.orig_hr_hw.tolist() == [[720, 1280]]

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        out = model(batch)

    expected_hr_tokens = 180 * 320  # 57,600 tokens at 720p with patch_size=4.
    assert out.pred_t.shape == (expected_hr_tokens, 48)
    assert out.pred_mid.shape == (expected_hr_tokens, 48)
    assert out.pred_t1.shape == (expected_hr_tokens, 48)
    assert out.aux_lr_mid is None
    assert out.aux_lr_enc is None
    assert torch.isfinite(out.pred_mid).all()


def test_litestk_config_class_importable() -> None:
    """Lightweight CPU sanity check that ModelConfig (and LiteSTK when kernels exist) are wired cleanly."""
    cfg = _tiny_cfg(track="A")
    assert cfg.c_t % 64 == 0
    assert cfg.c0 % 16 == 0
    assert cfg.decoder_mixer == "gdn_bidir"
    assert cfg.decoder_mixer_depth == 2
    assert cfg.use_rope_2d is True
    assert cfg.use_frame_embed is True
    assert cfg.use_gated_mid_skip is True
    assert cfg.use_trunk_pair_attn is True
    assert cfg.interp_kv_stride == 1
    assert cfg.use_gated_mid_bicubic is True
    assert cfg.use_aux_enc_head is False
    assert ModelConfig().use_aux_enc_head is False
    assert _tiny_cfg(track="A", use_aux_enc_head=True).use_aux_enc_head is True
    if HAS_ALL_KERNELS:
        assert LiteSTK is not None
