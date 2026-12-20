"""End-to-end smoke test suite running on the isolated HF `smoke/` sandbox."""

from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Ensure project root is importable when executed directly as a script.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from LiveST.Data.collator import VarlenSTVSRCollator  # noqa: E402
from LiveST.Engine.checkpoint import CheckpointManager  # noqa: E402
from LiveST.Engine.evaluator import STVSREvaluator  # noqa: E402
from LiveST.Engine.trainer import STVSRTrainer  # noqa: E402
from LiveST.Models.litest_k import build_litest_k  # noqa: E402
from LiveST.Utils.config import ExperimentConfig, load_config  # noqa: E402
from LiveST.Utils.env import check_disk_budget, get_gpu_info, seed_everything  # noqa: E402
from LiveST.Utils.hf_sync import HFStorageManager, compute_sha256  # noqa: E402
from Scripts.complexity import profile_litest_k_complexity  # noqa: E402


def _make_synthetic_triplet(h: int, w: int, seed: int) -> dict[str, Any]:
    gen = torch.Generator().manual_seed(seed)
    return {
        "im1": torch.randint(0, 256, (3, h, w), dtype=torch.uint8, generator=gen),
        "im2": torch.randint(0, 256, (3, h, w), dtype=torch.uint8, generator=gen),
        "im3": torch.randint(0, 256, (3, h, w), dtype=torch.uint8, generator=gen),
        "sample_id": f"smoke_{seed:04d}",
        "clip_name": "smoke_clip",
    }


def _encode_png_bytes(img_chw: torch.Tensor) -> bytes:
    arr = img_chw.permute(1, 2, 0).cpu().numpy()
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _build_dummy_loader(
    samples: list[dict[str, Any]],
    collator: VarlenSTVSRCollator,
    batch_size: int = 2,
    num_batches: int = 1,
) -> list[Any]:
    batches: list[Any] = []
    n = len(samples)
    for b_idx in range(num_batches):
        chunk = [samples[(b_idx * batch_size + i) % n] for i in range(batch_size)]
        batches.append(collator(chunk))
    return batches


def _step_1_kernel_imports_and_step(device: torch.device) -> dict[str, Any]:
    import deltanet_v2  # noqa: F401
    import varlen_transformer  # noqa: F401
    import varlen_convolution  # noqa: F401
    import vision_deltanet  # noqa: F401

    return {"status": "PASS", "device": str(device)}


def _step_2_parquet_hf_roundtrip(
    hf: HFStorageManager,
    tmp_dir: Path,
    skip_hf: bool,
) -> dict[str, Any]:
    sample = _make_synthetic_triplet(128, 128, seed=101)
    table = pa.table(
        {
            "im1": pa.array([_encode_png_bytes(sample["im1"])], type=pa.binary()),
            "im2": pa.array([_encode_png_bytes(sample["im2"])], type=pa.binary()),
            "im3": pa.array([_encode_png_bytes(sample["im3"])], type=pa.binary()),
            "sequence_id": pa.array(["smoke_0001"], type=pa.string()),
        }
    )
    shard_path = tmp_dir / "smoke_shard_0000.parquet"
    pq.write_table(table, shard_path, compression="zstd")
    local_sha = compute_sha256(shard_path)

    if skip_hf or not hf.enabled or not hf.has_token:
        return {"status": "PASS (local only)", "sha256": local_sha}

    remote_rel = "data/smoke_shard_0000.parquet"
    uploaded_sha = hf.upload_file(shard_path, remote_rel, commit_message="smoke: shard roundtrip")
    assert uploaded_sha == local_sha
    downloaded = hf.download_file(remote_rel, tmp_dir / "downloaded.parquet", expected_sha256=local_sha, force=True)
    assert compute_sha256(downloaded) == local_sha
    return {"status": "PASS", "sha256": local_sha}


def _step_3_patch_roundtrip(device: torch.device) -> dict[str, Any]:
    from varlen_convolution import images_to_varlen_patches, varlen_patches_to_images

    imgs = [
        torch.rand(3, 128, 128, device=device, dtype=torch.float32),
        torch.rand(3, 130, 194, device=device, dtype=torch.float32),
    ]
    tokens, cu, hw, orig_hw = images_to_varlen_patches(imgs, patch_size=4, dtype=torch.float16)
    rec = varlen_patches_to_images(tokens.float(), cu, hw, patch_size=4, orig_hw=orig_hw)
    max_err = max(float((o - r).abs().max().item()) for o, r in zip(imgs, rec))
    assert max_err <= 2e-3, f"Patch round-trip error too large: {max_err}"
    return {"status": "PASS", "max_err_fp16": round(max_err, 6)}


def _step_4_stage1_train_and_resume(
    cfg: ExperimentConfig,
    hf: HFStorageManager | None,
    tmp_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    stage_dir = f"checkpoints/{cfg.model.track}/{cfg.model.model_size}/{cfg.train.run_name}/stage1"
    ckpt_local = tmp_dir / "stage1_ckpt"

    samples = [
        _make_synthetic_triplet(128, 128, seed=1),
        _make_synthetic_triplet(192, 192, seed=2),
        _make_synthetic_triplet(128, 160, seed=3),
        _make_synthetic_triplet(160, 160, seed=4),
    ]
    collator = VarlenSTVSRCollator(
        track=cfg.model.track,
        patch_size=cfg.model.patch_size,
        dtype=torch.float16,
        interp_kv_stride=cfg.model.interp_kv_stride,
    )
    half_steps = max(2, int(cfg.train.stage1_steps) // 2)
    full_steps = int(cfg.train.stage1_steps)

    # First leg: fresh run up to half_steps.
    cfg.train.resume = False
    seed_everything(cfg.train.seed)
    model_1 = build_litest_k(cfg.model)
    ckpt_1 = CheckpointManager(ckpt_local, hf_manager=hf, stage_rel_dir=stage_dir)
    trainer_1 = STVSRTrainer(cfg, model_1, ckpt_1, stage=1, device=device)
    loader_1 = _build_dummy_loader(samples, collator, batch_size=2, num_batches=4)
    t0 = time.perf_counter()
    res_1 = trainer_1.fit(loader_1, max_steps=half_steps)
    dt_1 = time.perf_counter() - t0
    assert res_1["step"] == half_steps

    # Second leg: resume from last/ up to full_steps.
    cfg.train.resume = True
    model_2 = build_litest_k(cfg.model)
    ckpt_2 = CheckpointManager(ckpt_local, hf_manager=hf, stage_rel_dir=stage_dir)
    trainer_2 = STVSRTrainer(cfg, model_2, ckpt_2, stage=1, device=device)
    loader_2 = _build_dummy_loader(samples, collator, batch_size=2, num_batches=4)
    res_2 = trainer_2.fit(loader_2, max_steps=full_steps)
    assert res_2["step"] == full_steps

    # Third leg: verify RESUME=False ignores prior step and restarts cleanly from 0.
    cfg.train.resume = False
    model_3 = build_litest_k(cfg.model)
    ckpt_3 = CheckpointManager(ckpt_local, hf_manager=hf, stage_rel_dir=stage_dir)
    trainer_3 = STVSRTrainer(cfg, model_3, ckpt_3, stage=1, device=device)
    loader_3 = _build_dummy_loader(samples, collator, batch_size=2, num_batches=2)
    res_3 = trainer_3.fit(loader_3, max_steps=2)
    assert res_3["step"] == 2

    return {
        "status": "PASS",
        "half_steps": half_steps,
        "resumed_to": res_2["step"],
        "fresh_overwrite_step": res_3["step"],
        "sec_per_step": round(dt_1 / max(1, half_steps), 4),
    }


def _step_5_stage2_train_and_eval(
    cfg: ExperimentConfig,
    hf: HFStorageManager | None,
    tmp_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    stage1_dir = f"checkpoints/{cfg.model.track}/{cfg.model.model_size}/{cfg.train.run_name}/stage1"
    stage2_dir = f"checkpoints/{cfg.model.track}/{cfg.model.model_size}/{cfg.train.run_name}/stage2"
    ckpt_local = tmp_dir / "stage2_ckpt"

    samples = [
        _make_synthetic_triplet(128, 128, seed=11),
        _make_synthetic_triplet(192, 192, seed=12),
    ]
    val_samples = [_make_synthetic_triplet(128, 128, seed=99)]
    collator = VarlenSTVSRCollator(
        track=cfg.model.track,
        patch_size=cfg.model.patch_size,
        dtype=torch.float16,
        interp_kv_stride=cfg.model.interp_kv_stride,
    )
    loader = _build_dummy_loader(samples, collator, batch_size=2, num_batches=2)

    cfg.train.resume = False
    cfg.train.val_every_steps = max(1, int(cfg.train.stage2_steps))
    model = build_litest_k(cfg.model)
    evaluator = STVSREvaluator(cfg.model, cfg.eval, device=device)
    ckpt_mgr = CheckpointManager(ckpt_local, hf_manager=hf, stage_rel_dir=stage2_dir)
    trainer = STVSRTrainer(cfg, model, ckpt_mgr, stage=2, device=device, evaluator=evaluator)
    res = trainer.fit(
        loader,
        val_dataset=val_samples,
        max_steps=int(cfg.train.stage2_steps),
        max_val_samples=1,
        prev_stage_rel_dir=stage1_dir,
    )
    assert res["step"] == int(cfg.train.stage2_steps)
    assert res["best_metric"] is not None and np.isfinite(res["best_metric"])
    return {"status": "PASS", "step": res["step"], "best_psnr": round(float(res["best_metric"]), 3)}


def _step_6_model_parity_and_complexity(cfg: ExperimentConfig, device: torch.device) -> dict[str, Any]:
    parity_diffs: dict[str, float] = {}
    for track in ("A", "B"):
        mcfg = cfg.model.__class__(**{**cfg.model.__dict__, "track": track})
        model = build_litest_k(mcfg).to(device).eval()
        collator = VarlenSTVSRCollator(
            track=track,
            patch_size=mcfg.patch_size,
            dtype=torch.float16,
            interp_kv_stride=mcfg.interp_kv_stride,
        )

        s1 = _make_synthetic_triplet(128, 128, seed=21)
        s2 = _make_synthetic_triplet(192, 192, seed=22)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            b_packed = collator([s1, s2]).to(device)
            out_p = model(b_packed)
            out_1 = model(collator([s1]).to(device))
            out_2 = model(collator([s2]).to(device))

        single_mid = torch.cat([out_1.pred_mid.float(), out_2.pred_mid.float()], dim=0)
        mean_diff = float((out_p.pred_mid.float() - single_mid).abs().mean().item())
        assert mean_diff < 5e-3, f"Track {track} parity failed: mean_diff={mean_diff}"
        parity_diffs[f"track_{track}_mean_diff"] = round(mean_diff, 6)

        # Full 720p shape & 45x80 trunk check.
        lr_hw = (180, 320) if track == "A" else (360, 640)
        b_full = collator(
            [
                {
                    "lr_t": torch.rand(3, *lr_hw, dtype=torch.float32),
                    "lr_t1": torch.rand(3, *lr_hw, dtype=torch.float32),
                }
            ]
        ).to(device)
        assert b_full.hw_tr.tolist() == [[45, 80], [45, 80]]
        assert b_full.orig_hr_hw.tolist() == [[720, 1280]]
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out_full = model(b_full)
        assert out_full.pred_mid.shape == (57600, 48)
        assert torch.isfinite(out_full.pred_mid).all()

    comp_a = profile_litest_k_complexity(cfg.model, track="A", lr_hw=(180, 320))
    return {
        "status": "PASS",
        **parity_diffs,
        "params_m": round(comp_a["params"] / 1e6, 3),
        "gmacs_track_a": round(comp_a["macs"] / 1e9, 3),
    }


def run_smoke_test(
    config_path: str = "Configs/base_track_a.yaml",
    overlay_path: str = "Configs/smoke.yaml",
    skip_hf: bool = False,
    output_json: str = "Assets/smoke_report.json",
) -> dict[str, Any]:
    """Execute end-to-end smoke test suite inside the isolated HF `smoke/` prefix."""
    cfg = load_config(config_path, overlay_paths=[overlay_path])
    if cfg.hf.prefix.strip("/") != "smoke":
        raise ValueError(
            f"Safety guard: smoke_test requires hf.prefix='smoke', got {cfg.hf.prefix!r}."
        )

    seed_everything(cfg.train.seed)
    disk = check_disk_budget([cfg.data.working_dir, cfg.data.temp_dir], cfg.data.max_working_gb)
    gpu = get_gpu_info()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hf = HFStorageManager(cfg.hf) if (not skip_hf and cfg.hf.enabled) else HFStorageManager(
        cfg.hf.__class__(**{**cfg.hf.__dict__, "enabled": False})
    )
    hf_for_ckpt = hf if (not skip_hf and hf.enabled and hf.has_token) else None

    report: dict[str, Any] = {
        "gpu": gpu,
        "disk": disk,
        "hf_prefix": cfg.hf.prefix,
        "hf_sync_active": hf_for_ckpt is not None,
        "steps": {},
    }

    with tempfile.TemporaryDirectory(prefix="livest_smoke_") as tmp:
        tmp_dir = Path(tmp)
        report["steps"]["1_kernel_imports"] = _step_1_kernel_imports_and_step(device)
        report["steps"]["2_parquet_hf_roundtrip"] = _step_2_parquet_hf_roundtrip(hf, tmp_dir, skip_hf)
        report["steps"]["3_patch_roundtrip"] = _step_3_patch_roundtrip(device)
        report["steps"]["4_stage1_train_resume"] = _step_4_stage1_train_and_resume(cfg, hf_for_ckpt, tmp_dir, device)
        report["steps"]["5_stage2_train_eval"] = _step_5_stage2_train_and_eval(cfg, hf_for_ckpt, tmp_dir, device)
        report["steps"]["6_parity_and_complexity"] = _step_6_model_parity_and_complexity(cfg, device)

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    if hf_for_ckpt is not None:
        hf_for_ckpt.upload_json(report, "smoke_report.json")

    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LiveST end-to-end smoke test on HF smoke/ sandbox.")
    parser.add_argument("--config", type=str, default="Configs/base_track_a.yaml")
    parser.add_argument("--overlay", type=str, default="Configs/smoke.yaml")
    parser.add_argument("--skip-hf", action="store_true", help="Run smoke test without uploading to HuggingFace.")
    parser.add_argument("--output", type=str, default="Assets/smoke_report.json")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if not torch.cuda.is_available():
        print("[WARN] CUDA is not available; LiveST custom kernels require a CUDA GPU to execute full smoke test.")
        sys.exit(0)
    report = run_smoke_test(
        config_path=args.config,
        overlay_path=args.overlay,
        skip_hf=args.skip_hf,
        output_json=args.output,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
