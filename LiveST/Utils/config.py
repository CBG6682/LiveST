"""Configuration dataclasses and YAML loader for LiveST (LiteST-K)."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, Sequence, get_args, get_origin, get_type_hints

import yaml


@dataclass
class ModelConfig:
    """Architecture hyperparameters for LiteST-K."""

    track: Literal["A", "B"] = "A"
    model_size: Literal["tiny", "small", "base"] = "small"
    patch_size: int = 4
    in_patch_channels: int = 48
    c0: int = 64
    c_t: int = 192
    l_trunk: int = 6
    l_interp: int = 3
    num_heads_q: int = 3
    num_heads_kv: int = 3
    mlp_ratio: float = 2.0
    stem_kernel: int = 3
    use_stem_refine_conv: bool = True
    activation: Literal["gelu", "prelu"] = "gelu"
    use_skip: bool = True
    skip_fuse: Literal["add", "concat"] = "add"
    use_peg: bool = True
    peg_every_n: int = 2
    use_trunk_attn: bool = True
    decoder_mixer: Literal["none", "attn", "gdn_unidir", "gdn_bidir"] = "gdn_bidir"
    decoder_mixer_depth: int = 2
    decoder_mixer_hi_res: bool = False
    decoder_mixer_hi_res_dim: int = 48
    track_a_upsample: Literal["r2_x2", "r4"] = "r2_x2"
    use_aux_lr_head: bool = True
    enable_t_embed: bool = False
    use_rope_2d: bool = True
    use_frame_embed: bool = True
    use_gated_mid_skip: bool = True
    use_trunk_pair_attn: bool = True
    interp_kv_stride: int = 1
    use_gated_mid_bicubic: bool = True
    use_aux_enc_head: bool = False


@dataclass
class DataConfig:
    """Dataset sources, storage budgets, and preprocessing settings."""

    stage1_dataset: str = "bijinc/vimeo-90k-medium"
    stage2_dataset: str = "danjacobellis/vimeo1080p"
    eval_vid4_repo: str = "Iceclear/REDS4"
    eval_vid4_file: str = "Vid4.zip"
    eval_vimeo_test_repo: str = "paschalc24/vimeo-90k-test-full"
    kaggle_adobe240_path: str = ""
    kaggle_gopro240_path: str = ""
    working_dir: str = "/kaggle/working"
    temp_dir: str = "/kaggle/temp"
    max_working_gb: float = 16.0
    data_budget_stage1_gb: float = 6.0
    data_budget_stage2_gb: float = 5.0
    stage1_max_shards: int | None = None
    stage2_max_train_shards: int = 10
    stage2_max_val_shards: int = 1
    stage2_max_triplets_per_video: int = 16
    stage2_strides: tuple[int, ...] = (1, 2)
    stage2_target_hw: tuple[int, int] = (720, 1280)
    val_ratio_vimeo: float = 0.01
    hr_codec: Literal["webp_lossless", "png", "jpeg95", "jpeg98"] = "jpeg95"
    crop_sizes_stage1: list[tuple[int, int]] = field(
        default_factory=lambda: [(192, 192), (256, 256)]
    )
    crop_sizes_stage2: list[tuple[int, int]] = field(
        default_factory=lambda: [(256, 256), (320, 320)]
    )
    num_workers: int = 4
    pin_memory: bool = True


@dataclass
class TrainConfig:
    """Optimization, loss weight, logging, and scheduling parameters."""

    run_name: str = "default"
    seed: int = 42
    resume: bool = True
    stages_to_run: list[str] = field(
        default_factory=lambda: ["preprocess", "pretrain", "finetune", "eval", "benchmark"]
    )
    stage1_steps: int = 40000
    stage2_steps: int = 3000
    token_budget_stage1: int = 8192
    token_budget_stage2: int = 8192
    grad_accum_steps: int = 1
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    lr_stage1: float = 2e-4
    lr_stage2: float = 2.0e-5
    lr_min: float = 1e-6
    warmup_steps: int = 1000
    warmup_steps_stage2: int = 200
    scaler_init_scale_stage1: float = 8192.0
    scaler_init_scale_stage2: float = 2048.0
    scaler_growth_interval: int = 500
    scaler_min_scale: float = 1.0
    adam_betas: tuple[float, float] = (0.9, 0.99)
    weight_decay: float = 0.0
    charb_eps: float = 1e-3
    w_t: float = 1.0
    w_t1: float = 1.0
    w_mid: float = 2.0
    w_aux_lr: float = 0.15
    w_aux_enc: float = 0.0
    w_temp: float = 0.05
    w_edge: float = 0.05
    w_fft: float = 0.02
    p_random_t: float = 0.0
    log_every_steps: int = 100
    val_every_steps: int = 2000
    val_every_steps_stage2: int = 500
    ckpt_every_steps: int = 5000
    hf_sync_every_minutes: float = 30.0
    budget_hours: float = 9.5


@dataclass
class HFConfig:
    """HuggingFace Hub storage configuration."""

    repo_id: str = "CBG6682/LiveST"
    repo_type: str = "model"
    token_secret_name: str = "HF_TOKEN"
    prefix: str = ""
    enabled: bool = True


@dataclass
class EvalConfig:
    """Evaluation metrics, visualization, and benchmark settings."""

    use_y_channel: bool = True
    crop_border: int = 4
    vid4_window_skip: int = 2
    compute_lpips: bool = True
    compute_tof: bool = True
    vis_top_k: int = 4
    bench_warmup: int = 20
    bench_iters: int = 100


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration container."""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    hf: HFConfig = field(default_factory=HFConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


# --- Merging, Conversion & Validation Helpers ---


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `update` into a copy of `base`."""
    merged = dict(base)
    for key, value in update.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _coerce_tuples(value: Any, hint: Any) -> Any:
    """Convert YAML lists to tuples where dataclass annotations expect tuples."""
    origin = get_origin(hint)
    args = get_args(hint)

    if origin is tuple and isinstance(value, (list, tuple)):
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce_tuples(v, args[0]) for v in value)
        if args:
            return tuple(_coerce_tuples(v, args[min(i, len(args) - 1)]) for i, v in enumerate(value))
        return tuple(value)

    if origin is list and isinstance(value, list) and args:
        return [_coerce_tuples(v, args[0]) for v in value]

    return value


def _build_dataclass(cls: type[Any], data: dict[str, Any]) -> Any:
    """Construct a dataclass instance from a dict with unknown-key checking."""
    valid_fields = {f.name for f in fields(cls)}
    unknown = sorted(set(data.keys()) - valid_fields)
    if unknown:
        raise ValueError(f"Unknown configuration keys for {cls.__name__}: {unknown}")

    type_hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        raw_val = data[f.name]
        hint = type_hints.get(f.name, Any)
        if is_dataclass(hint) and isinstance(raw_val, dict):
            kwargs[f.name] = _build_dataclass(hint, raw_val)
        else:
            kwargs[f.name] = _coerce_tuples(raw_val, hint)
    return cls(**kwargs)


def validate_config(cfg: ExperimentConfig) -> None:
    """Validate kernel alignment and architectural invariants."""
    m = cfg.model
    if m.track not in ("A", "B"):
        raise ValueError(f"Invalid model.track={m.track!r}; expected 'A' or 'B'.")
    if m.c_t <= 0 or m.c_t % 64 != 0:
        raise ValueError(f"model.c_t ({m.c_t}) must be a positive multiple of 64.")
    if m.c0 <= 0 or m.c0 % 16 != 0:
        raise ValueError(f"model.c0 ({m.c0}) must be a positive multiple of 16.")
    if m.num_heads_q != m.c_t // 64:
        raise ValueError(
            f"model.num_heads_q ({m.num_heads_q}) must equal model.c_t // 64 ({m.c_t // 64})."
        )
    if m.num_heads_kv <= 0 or m.num_heads_q % m.num_heads_kv != 0:
        raise ValueError(
            f"model.num_heads_q ({m.num_heads_q}) must be divisible by model.num_heads_kv ({m.num_heads_kv})."
        )
    if m.decoder_mixer == "attn" and m.c0 % 64 != 0:
        raise ValueError(
            f"model.decoder_mixer='attn' requires model.c0 ({m.c0}) to be divisible by 64."
        )
    if m.decoder_mixer_depth <= 0:
        raise ValueError(
            f"model.decoder_mixer_depth ({m.decoder_mixer_depth}) must be positive."
        )
    if m.patch_size != 4:
        raise ValueError(f"model.patch_size ({m.patch_size}) must be 4.")
    if m.stem_kernel not in (3, 5):
        raise ValueError(f"model.stem_kernel ({m.stem_kernel}) must be 3 or 5.")
    if m.peg_every_n <= 0:
        raise ValueError(f"model.peg_every_n ({m.peg_every_n}) must be positive.")
    if m.interp_kv_stride not in (1, 2):
        raise ValueError(
            f"model.interp_kv_stride ({m.interp_kv_stride}) must be 1 or 2."
        )
    if cfg.data.stage2_max_triplets_per_video < 1:
        raise ValueError(
            f"data.stage2_max_triplets_per_video ({cfg.data.stage2_max_triplets_per_video}) "
            "must be at least 1."
        )
    t = cfg.train
    if t.w_aux_enc < 0.0:
        raise ValueError(f"train.w_aux_enc ({t.w_aux_enc}) must be non-negative.")
    if t.scaler_init_scale_stage1 <= 0.0:
        raise ValueError(
            f"train.scaler_init_scale_stage1 ({t.scaler_init_scale_stage1}) must be positive."
        )
    if t.scaler_init_scale_stage2 <= 0.0:
        raise ValueError(
            f"train.scaler_init_scale_stage2 ({t.scaler_init_scale_stage2}) must be positive."
        )
    if t.scaler_growth_interval < 1:
        raise ValueError(
            f"train.scaler_growth_interval ({t.scaler_growth_interval}) must be at least 1."
        )
    if t.scaler_min_scale <= 0.0:
        raise ValueError(
            f"train.scaler_min_scale ({t.scaler_min_scale}) must be positive."
        )
    if t.val_every_steps_stage2 < 0:
        raise ValueError(
            f"train.val_every_steps_stage2 ({t.val_every_steps_stage2}) must be non-negative."
        )

    crop_multiple = 16 if m.track == "A" else 8
    for stage_name, sizes in (
        ("crop_sizes_stage1", cfg.data.crop_sizes_stage1),
        ("crop_sizes_stage2", cfg.data.crop_sizes_stage2),
    ):
        for h, w in sizes:
            if h % crop_multiple != 0 or w % crop_multiple != 0:
                raise ValueError(
                    f"data.{stage_name} entry ({h}, {w}) must be divisible by {crop_multiple} "
                    f"for Track {m.track}."
                )


def _read_yaml_dict(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Config file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as fh:
        content = yaml.safe_load(fh)
    if content is None:
        return {}
    if not isinstance(content, dict):
        raise ValueError(f"Config file {file_path} must contain a YAML mapping.")
    return content


def load_config(
    path: str,
    overlay_paths: Sequence[str] | None = None,
    overrides: dict[str, Any] | None = None,
) -> ExperimentConfig:
    """Load an ExperimentConfig from a base YAML, optional overlays, and nested overrides.

    Parameters
    ----------
    path:
        Path to the base YAML configuration file.
    overlay_paths:
        Optional sequence of YAML files merged sequentially on top of the base config.
    overrides:
        Optional nested dict merged last (e.g. from CLI `--set section.key=val`).

    Returns
    -------
    ExperimentConfig
        Validated experiment configuration dataclass.
    """
    merged = _read_yaml_dict(path)
    if overlay_paths:
        for overlay in overlay_paths:
            merged = _deep_merge(merged, _read_yaml_dict(overlay))
    if overrides:
        merged = _deep_merge(merged, overrides)

    cfg = _build_dataclass(ExperimentConfig, merged)
    validate_config(cfg)
    return cfg
