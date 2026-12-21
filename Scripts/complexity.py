"""Analytical parameter, MAC, and FLOP complexity profiler for LiteST-K."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable when executed directly as a script.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from LiveST.Utils.config import ModelConfig, load_config  # noqa: E402


def _round_up_16(value: float) -> int:
    return max(16, int(math.ceil(value / 16.0)) * 16)


def _conv_stats(
    n_tokens: int,
    c_in: int,
    c_out: int,
    k: int,
    bias: bool = False,
) -> tuple[int, int]:
    """Return (params, macs) for a 2D convolution over packed tokens."""
    params = k * k * c_in * c_out + (c_out if bias else 0)
    macs = n_tokens * k * k * c_in * c_out
    return params, macs


def _linear_stats(n_tokens: int, d_in: int, d_out: int, bias: bool = False) -> tuple[int, int]:
    """Return (params, macs) for a linear projection over packed tokens."""
    params = d_in * d_out + (d_out if bias else 0)
    macs = n_tokens * d_in * d_out
    return params, macs


def _swiglu_stats(n_tokens: int, dim: int, hidden_dim: int) -> tuple[int, int]:
    """Return (params, macs) for a bias-free SwiGLU MLP."""
    p_gu, m_gu = _linear_stats(n_tokens, dim, 2 * hidden_dim, bias=False)
    p_dn, m_dn = _linear_stats(n_tokens, hidden_dim, dim, bias=False)
    return p_gu + p_dn, m_gu + m_dn


def _self_attn_stats(
    n_tokens_per_frame: int,
    n_frames: int,
    dim: int,
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int = 64,
) -> tuple[int, int]:
    """Return (params, macs) for packed GQA/MHA self-attention (no bias)."""
    d_q = num_heads_q * head_dim
    d_kv = num_heads_kv * head_dim
    total_tokens = n_tokens_per_frame * n_frames

    params = dim * (d_q + 2 * d_kv + dim)
    proj_macs = total_tokens * params
    # QK^T and AV matrix products per frame.
    attn_macs = 2 * n_frames * (n_tokens_per_frame**2) * d_q
    return params, proj_macs + attn_macs


def _cross_attn_stats(
    n_q: int,
    n_kv: int,
    dim: int,
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int = 64,
) -> tuple[int, int]:
    """Return (params, macs) for cross-attention from midpoint queries to endpoint K/V."""
    d_q = num_heads_q * head_dim
    d_kv = num_heads_kv * head_dim

    params = dim * (d_q + 2 * d_kv + dim)
    proj_macs = n_q * dim * (d_q + dim) + n_kv * dim * (2 * d_kv)
    attn_macs = 2 * n_q * n_kv * d_q
    return params, proj_macs + attn_macs


def _vision_gdn_stats(
    n_tokens: int,
    dim: int,
    bidirectional: bool = False,
    hidden_dim: int | None = None,
    conv_size: int = 4,
) -> tuple[int, int]:
    """Estimate (params, macs) for VisionDeltaBlock (shared-weight bidir + fused SwiGLU)."""
    num_q_heads = max(1, (dim + 63) // 64)
    num_kv_heads = num_q_heads
    d_k = 64
    d_v = 64
    d_q_total = num_q_heads * d_k
    d_k_total = num_kv_heads * d_k
    d_v_total = num_kv_heads * d_v
    d_qkv_total = d_q_total + d_k_total + d_v_total
    d_out_total = num_q_heads * d_v
    dirs = 2 if bidirectional else 1

    # W_proj splits: [q, k, v, b, w, f, o_gate]. Weights are shared across directions.
    total_proj_dim = (
        d_q_total + d_k_total + d_v_total + d_k_total + d_v_total + d_k_total + d_out_total
    )
    p_proj, m_proj = _linear_stats(n_tokens, dim, total_proj_dim, bias=False)
    p_conv = conv_size * d_qkv_total
    m_conv = dirs * n_tokens * conv_size * d_qkv_total
    p_aux = num_kv_heads + num_kv_heads * d_k + d_v  # A_log, dt_bias, o_norm_weight
    p_out, m_out = _linear_stats(n_tokens, d_out_total, dim, bias=False)

    # Recurrent state update + readout per token per direction (~4 * H_kv * d_k * d_v).
    scan_macs = dirs * n_tokens * (4 * num_kv_heads * d_k * d_v)

    params = p_proj + p_conv + p_aux + p_out
    macs = m_proj + m_conv + scan_macs + m_out

    eff_hidden = (2 * dim) if hidden_dim is None else int(hidden_dim)
    if eff_hidden > 0:
        p_mlp, m_mlp = _swiglu_stats(n_tokens, dim, eff_hidden)
        params += 2 * dim + p_mlp  # norm1_weight, norm2_weight, SwiGLU MLP
        macs += m_mlp

    return params, macs


def _default_lr_hw(track: str, hr_hw: tuple[int, int] = (720, 1280)) -> tuple[int, int]:
    scale = 4 if track == "A" else 2
    return (hr_hw[0] // scale, hr_hw[1] // scale)


def profile_litest_k_complexity(
    cfg: ModelConfig,
    track: str | None = None,
    lr_hw: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Compute exact analytical params, MACs, and FLOPs for a single B=1 STVSR pair.

    Parameters
    ----------
    cfg:
        LiteST-K model configuration.
    track:
        Optional track override ('A' for x4, 'B' for x2). Defaults to ``cfg.track``.
    lr_hw:
        LR input spatial resolution ``(H_lr, W_lr)``. Defaults to 720p divided by track scale.

    Returns
    -------
    dict[str, Any]
        Summary containing per-module breakdowns and totals (MACs, FLOPs = 2 * MACs, params).
    """
    active_track = (track or cfg.track).upper()
    if active_track not in ("A", "B"):
        raise ValueError(f"track must be 'A' or 'B', got {active_track!r}.")

    h_lr, w_lr = lr_hw if lr_hw is not None else _default_lr_hw(active_track)
    p = cfg.patch_size
    if h_lr % p != 0 or w_lr % p != 0:
        raise ValueError(f"lr_hw=({h_lr}, {w_lr}) must be divisible by patch_size={p}.")

    scale = 4 if active_track == "A" else 2
    h_hr, w_hr = h_lr * scale, w_lr * scale
    h_stem, w_stem = h_lr // p, w_lr // p
    n_stem = h_stem * w_stem

    entry_stride = 2 if active_track == "B" else 1
    h_tr = (h_stem + entry_stride - 1) // entry_stride
    w_tr = (w_stem + entry_stride - 1) // entry_stride
    n_tr = h_tr * w_tr

    kv_stride = int(getattr(cfg, "interp_kv_stride", 1))
    if kv_stride == 1:
        h_kv, w_kv = h_tr, w_tr
    else:
        h_kv = (h_tr + 1) // 2
        w_kv = (w_tr + 1) // 2
    n_kv = h_kv * w_kv

    c_in = cfg.in_patch_channels
    c0 = cfg.c0
    c_t = cfg.c_t
    mlp_hidden = _round_up_16(c_t * cfg.mlp_ratio)

    breakdown: dict[str, dict[str, int]] = {}

    def _add(name: str, params: int, macs: int) -> None:
        breakdown[name] = {
            "params": int(params),
            "macs": int(macs),
            "flops": int(2 * macs),
        }

    # 1. Stem (2 frames at LR patch grid).
    p_pe, m_pe = _conv_stats(2 * n_stem, c_in, c0, cfg.stem_kernel)
    p_stem, m_stem = p_pe, m_pe
    if cfg.use_stem_refine_conv:
        p_sr, m_sr = _conv_stats(2 * n_stem, c0, c0, 3)
        p_stem += p_sr
        m_stem += m_sr
    _add("stem", p_stem, m_stem)

    # 2. Track Entry (2 frames).
    p_ent, m_ent = _conv_stats(2 * n_stem, c0, c_t, 3)
    if entry_stride == 2:
        m_ent = 2 * n_tr * 9 * c0 * c_t
    _add("track_entry", p_ent, m_ent)

    # 3. Varlen Trunk (2 frames at trunk grid; odd blocks may run joint pair self-attention).
    p_tr_tot, m_tr_tot = 0, 0
    use_pair_attn = bool(getattr(cfg, "use_trunk_pair_attn", False))
    if use_pair_attn and cfg.use_frame_embed and cfg.use_trunk_attn:
        p_tr_tot += 2 * c_t  # trunk frame_emb
    for idx in range(cfg.l_trunk):
        if cfg.use_peg and (idx % cfg.peg_every_n == 0):
            p_peg, m_peg = _conv_stats(2 * n_tr, c_t, c_t, 3)
            p_tr_tot += p_peg
            m_tr_tot += m_peg
        if cfg.use_trunk_attn:
            is_pair = use_pair_attn and (idx % 2 == 1)
            p_sa, m_sa = _self_attn_stats(
                n_tokens_per_frame=(2 * n_tr) if is_pair else n_tr,
                n_frames=1 if is_pair else 2,
                dim=c_t,
                num_heads_q=cfg.num_heads_q,
                num_heads_kv=cfg.num_heads_kv,
                head_dim=64,
            )
            p_tr_tot += p_sa + c_t  # RMSNorm weight
            m_tr_tot += m_sa
        p_mlp, m_mlp = _swiglu_stats(2 * n_tr, c_t, mlp_hidden)
        p_tr_tot += p_mlp + c_t
        m_tr_tot += m_mlp
    p_tr_tot += c_t  # norm_out
    _add("trunk", p_tr_tot, m_tr_tot)

    # 4. Temporal Interpolator (1 midpoint frame attending to 2 endpoint frames).
    p_ip_q, m_ip_q = _linear_stats(n_tr, 3 * c_t, c_t, bias=False)
    p_ip_kv, m_ip_kv = _conv_stats(2 * n_kv, c_t, c_t, 3)
    p_ip_tot = p_ip_q + p_ip_kv + c_t  # norm_out
    m_ip_tot = m_ip_q + m_ip_kv

    # Query local positional encoding (q_peg) on the midpoint trunk grid.
    p_qpeg, m_qpeg = _conv_stats(n_tr, c_t, c_t, 3)
    p_ip_tot += p_qpeg
    m_ip_tot += m_qpeg

    if cfg.use_frame_embed:
        p_ip_tot += 2 * c_t

    if cfg.enable_t_embed:
        num_freqs = 32
        p_te = (2 * num_freqs * c_t + c_t) + (c_t * c_t + c_t)
        m_te = (2 * num_freqs * c_t) + (c_t * c_t)
        p_ip_tot += p_te
        m_ip_tot += m_te

    for idx in range(cfg.l_interp):
        if idx % 2 == 1:
            p_bpeg, m_bpeg = _conv_stats(n_tr, c_t, c_t, 3)
            p_ip_tot += p_bpeg
            m_ip_tot += m_bpeg
        p_ca, m_ca = _cross_attn_stats(
            n_q=n_tr,
            n_kv=2 * n_kv,
            dim=c_t,
            num_heads_q=cfg.num_heads_q,
            num_heads_kv=cfg.num_heads_kv,
            head_dim=64,
        )
        p_mlp, m_mlp = _swiglu_stats(n_tr, c_t, mlp_hidden)
        p_ip_tot += p_ca + p_mlp + 3 * c_t  # norm_q, norm_kv, norm_mlp
        m_ip_tot += m_ca + m_mlp
    _add("interpolator", p_ip_tot, m_ip_tot)

    # 5. Shared 3B Decoder (3 frames).
    p_dec_tot, m_dec_tot = 0, 0
    if cfg.use_skip and cfg.use_gated_mid_skip:
        p_gate, m_gate = _linear_stats(n_stem, 3 * c0, 2 * c0, bias=True)
        p_dec_tot += p_gate
        m_dec_tot += m_gate
    if cfg.use_skip:
        if active_track == "A":
            if cfg.skip_fuse == "concat":
                p_sk, m_sk = _linear_stats(3 * n_tr, c_t + c0, c_t, bias=False)
                p_dec_tot += p_sk
                m_dec_tot += m_sk
            elif c0 != c_t:
                p_sk, m_sk = _linear_stats(3 * n_tr, c0, c_t, bias=False)
                p_dec_tot += p_sk
                m_dec_tot += m_sk
        elif cfg.skip_fuse == "concat":
            p_sk, m_sk = _linear_stats(3 * (2 * h_tr * 2 * w_tr), 2 * c0, c0, bias=False)
            p_dec_tot += p_sk
            m_dec_tot += m_sk

    use_gated_mid_bic = bool(getattr(cfg, "use_gated_mid_bicubic", False))
    if active_track == "A" and cfg.track_a_upsample == "r4":
        p_u1, m_u1 = _conv_stats(3 * n_tr, c_t, 16 * c_in, 3)
        p_dec_tot += p_u1
        m_dec_tot += m_u1
        if use_gated_mid_bic:
            p_mb, m_mb = _conv_stats(n_tr, c_t, 16 * 16, 3)
            p_dec_tot += p_mb
            m_dec_tot += m_mb
    else:
        n_dec = (2 * h_tr) * (2 * w_tr)
        p_u1, m_u1 = _conv_stats(3 * n_tr, c_t, 4 * c0, 3)
        p_dec_tot += p_u1
        m_dec_tot += m_u1

        mixer_depth = max(1, int(cfg.decoder_mixer_depth))
        if cfg.decoder_mixer == "attn":
            n_heads = max(1, c0 // 64)
            p_mx, m_mx = _self_attn_stats(
                n_tokens_per_frame=n_dec,
                n_frames=3,
                dim=c0,
                num_heads_q=n_heads,
                num_heads_kv=n_heads,
                head_dim=64,
            )
            p_dec_tot += mixer_depth * (p_mx + c0)
            m_dec_tot += mixer_depth * m_mx
        elif cfg.decoder_mixer in ("gdn_unidir", "gdn_bidir"):
            p_mx, m_mx = _vision_gdn_stats(
                n_tokens=3 * n_dec,
                dim=c0,
                bidirectional=(cfg.decoder_mixer == "gdn_bidir"),
                hidden_dim=2 * c0,
            )
            p_dec_tot += mixer_depth * p_mx
            m_dec_tot += mixer_depth * m_mx

        p_rf, m_rf = _conv_stats(3 * n_dec, c0, c0, 3)
        p_rf2, m_rf2 = _conv_stats(3 * n_dec, c0, c0, 3)
        p_u2, m_u2 = _conv_stats(3 * n_dec, c0, 4 * c_in, 5)
        p_dec_tot += c0 + p_rf + c0 + p_rf2 + c0 + p_u2  # up1_act, refine, refine_act, refine2, norm_out, up_conv2
        m_dec_tot += m_rf + m_rf2 + m_u2
        if use_gated_mid_bic:
            p_mb, m_mb = _conv_stats(n_dec, c0, 4 * 16, 3)
            p_dec_tot += p_mb
            m_dec_tot += m_mb
    _add("decoder", p_dec_tot, m_dec_tot)

    # 6. Training-only AuxLRHead & aux_enc_head (excluded from inference MACs/FLOPs).
    aux_params = 0
    if cfg.use_aux_lr_head:
        if active_track == "B":
            aux_lr_params, _ = _conv_stats(n_tr, c_t, 4 * c_in, 3)
        else:
            aux_lr_params, _ = _conv_stats(n_tr, c_t, c_in, 3)
        aux_params += aux_lr_params
    if getattr(cfg, "use_aux_enc_head", False):
        if active_track == "B":
            aux_enc_params, _ = _conv_stats(n_tr, c_t, 4 * c_in, 3)
        else:
            aux_enc_params, _ = _conv_stats(n_tr, c_t, c_in, 3)
        aux_params += aux_enc_params

    infer_params = sum(item["params"] for item in breakdown.values())
    total_macs = sum(item["macs"] for item in breakdown.values())
    total_flops = 2 * total_macs

    return {
        "track": active_track,
        "model_size": cfg.model_size,
        "decoder_mixer": cfg.decoder_mixer,
        "decoder_mixer_depth": cfg.decoder_mixer_depth,
        "lr_hw": [h_lr, w_lr],
        "hr_hw": [h_hr, w_hr],
        "trunk_hw": [h_tr, w_tr],
        "params": infer_params,
        "params_with_aux": infer_params + aux_params,
        "aux_params": aux_params,
        "macs": total_macs,
        "flops": total_flops,
        "gmacs": total_macs / 1e9,
        "gflops": total_flops / 1e9,
        "breakdown": breakdown,
    }


def _format_markdown_table(results: list[dict[str, Any]]) -> str:
    header = (
        "| Track | Size | Mixer | LR -> HR | Trunk | Params (M) | "
        "GMACs | GFLOPs |\n"
        "|---|---|---|---|---|---:|---:|---:|"
    )
    rows = []
    for r in results:
        lr = f"{r['lr_hw'][0]}x{r['lr_hw'][1]}"
        hr = f"{r['hr_hw'][0]}x{r['hr_hw'][1]}"
        tr = f"{r['trunk_hw'][0]}x{r['trunk_hw'][1]}"
        rows.append(
            f"| {r['track']} | {r['model_size']} | {r['decoder_mixer']} | "
            f"{lr} -> {hr} | {tr} | {r['params'] / 1e6:.2f} | "
            f"{r['gmacs']:.2f} | {r['gflops']:.2f} |"
        )
    return "\n".join([header, *rows])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Profile LiteST-K Params, MACs, and FLOPs.")
    parser.add_argument(
        "--base-configs",
        nargs="+",
        default=["Configs/base_track_a.yaml", "Configs/base_track_b.yaml"],
        help="Base YAML configs to evaluate.",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        default=["tiny", "small", "base"],
        choices=["tiny", "small", "base"],
        help="Model sizes to profile.",
    )
    parser.add_argument("--csv", type=str, default="", help="Optional output CSV path.")
    parser.add_argument("--json", type=str, default="", help="Optional output JSON path.")
    args = parser.parse_args(argv)

    overlay_map = {
        "tiny": ["Configs/model_tiny.yaml"],
        "base": ["Configs/model_base.yaml"],
        "small": [],
    }

    results: list[dict[str, Any]] = []
    for base_cfg_path in args.base_configs:
        for size in args.sizes:
            overlays = [p for p in overlay_map[size] if Path(p).is_file()]
            cfg = load_config(base_cfg_path, overlay_paths=overlays or None)
            results.append(profile_litest_k_complexity(cfg.model))

    print(_format_markdown_table(results))

    if args.csv:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "track",
            "model_size",
            "decoder_mixer",
            "lr_hw",
            "hr_hw",
            "trunk_hw",
            "params",
            "params_with_aux",
            "aux_params",
            "macs",
            "flops",
            "gmacs",
            "gflops",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in results:
                writer.writerow({k: row[k] for k in fieldnames})

    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with json_path.open("w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
