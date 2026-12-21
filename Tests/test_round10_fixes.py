"""CPU unit tests covering Round 10 fixes: edge/FFT losses, Vid4 tOF guards, baselines, and artifact sync."""

from __future__ import annotations

import importlib
import json
import sys
import types
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from PIL import Image

from Benchmark.baselines import evaluate_baseline_predictor
from LiveST.Data import preprocessing
from LiveST.Modules.losses import VarlenFFTLoss, VarlenMultiScaleEdgeLoss
from LiveST.Utils.config import EvalConfig, ExperimentConfig, ModelConfig
from Scripts.sync_artifacts import sync_run_artifacts


def _pack_synthetic_batch(
    shapes_hw: list[tuple[int, int]],
    patch_size: int = 4,
    dtype: torch.dtype = torch.float16,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    c = patch_size * patch_size * 3
    cu = [0]
    hw: list[list[int]] = []
    segs: list[torch.Tensor] = []
    for h_p, w_p in shapes_hw:
        n = h_p * w_p
        segs.append(torch.rand(n, c, generator=gen, dtype=torch.float32))
        cu.append(cu[-1] + n)
        hw.append([h_p, w_p])
    target = torch.cat(segs, dim=0).to(dtype)
    noise = (0.05 * torch.randn(target.shape, generator=gen, dtype=torch.float32)).to(dtype)
    pred = (target.float() + noise.float()).clamp(0.0, 1.0).to(dtype)
    return (
        pred.clone().detach().requires_grad_(True),
        target.detach(),
        torch.tensor(cu, dtype=torch.int32),
        torch.tensor(hw, dtype=torch.int32),
    )


def test_varlen_multiscale_edge_loss_cpu() -> None:
    """Verify VarlenMultiScaleEdgeLoss runs in FP32, yields finite grads, and is minimal at exact match."""
    criterion = VarlenMultiScaleEdgeLoss(eps=1e-3, scales=2)
    pred, target, cu, hw = _pack_synthetic_batch([(8, 8), (6, 10)], patch_size=4, dtype=torch.float16, seed=1)

    loss_diff = criterion(pred, target, cu, hw, patch_size=4)
    assert loss_diff.dtype == torch.float32
    assert loss_diff.ndim == 0
    assert torch.isfinite(loss_diff) and float(loss_diff.item()) > 0.0

    loss_diff.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()

    with torch.no_grad():
        loss_same = criterion(target.float(), target.float(), cu, hw, patch_size=4)
    assert loss_same.dtype == torch.float32
    assert float(loss_same.item()) < float(loss_diff.item())
    assert abs(float(loss_same.item()) - 1e-3) < 1e-5


def test_varlen_fft_loss_cpu() -> None:
    """Verify VarlenFFTLoss runs in FP32, yields finite grads, and is minimal at exact match."""
    criterion = VarlenFFTLoss(eps=1e-3)
    pred, target, cu, hw = _pack_synthetic_batch([(8, 8), (6, 10)], patch_size=4, dtype=torch.float16, seed=2)

    loss_diff = criterion(pred, target, cu, hw, patch_size=4)
    assert loss_diff.dtype == torch.float32
    assert loss_diff.ndim == 0
    assert torch.isfinite(loss_diff) and float(loss_diff.item()) > 0.0

    loss_diff.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()

    with torch.no_grad():
        loss_same = criterion(target.float(), target.float(), cu, hw, patch_size=4)
    assert loss_same.dtype == torch.float32
    assert float(loss_same.item()) < float(loss_diff.item())
    assert abs(float(loss_same.item()) - 1e-3) < 1e-5


def test_evaluator_vid4_shape_mismatch_tof_guard(monkeypatch: Any) -> None:
    """Verify STVSREvaluator resets tOF history when consecutive frames share generic clip_name with different HxW."""
    stubbed_varlen_conv = "varlen_convolution" not in sys.modules
    had_evaluator = "LiveST.Engine.evaluator" in sys.modules
    had_collator = "LiveST.Data.collator" in sys.modules
    if stubbed_varlen_conv:
        stub = types.ModuleType("varlen_convolution")
        stub.varlen_patches_to_images = lambda *args, **kwargs: []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "varlen_convolution", stub)

    try:
        eval_mod = importlib.import_module("LiveST.Engine.evaluator")
        monkeypatch.setattr(eval_mod, "VarlenSTVSRCollator", lambda **kwargs: object())

        evaluator = eval_mod.STVSREvaluator(
            model_cfg=ModelConfig(track="A", patch_size=4, interp_kv_stride=1),
            eval_cfg=EvalConfig(compute_lpips=False, compute_tof=True, crop_border=4, use_y_channel=True),
            device="cpu",
        )

        def _fake_predict(_model: nn.Module, sample: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            im1 = sample["im1"].float() / 255.0
            im2 = sample["im2"].float() / 255.0
            im3 = sample["im3"].float() / 255.0
            return im1, im2, im3

        monkeypatch.setattr(evaluator, "predict_sample", _fake_predict)

        gen = torch.Generator().manual_seed(5)
        dataset = [
            {
                "im1": torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8, generator=gen),
                "im2": torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8, generator=gen),
                "im3": torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8, generator=gen),
                "clip_name": "GT",
                "sample_id": "0001",
            },
            {
                "im1": torch.randint(0, 256, (3, 48, 80), dtype=torch.uint8, generator=gen),
                "im2": torch.randint(0, 256, (3, 48, 80), dtype=torch.uint8, generator=gen),
                "im3": torch.randint(0, 256, (3, 48, 80), dtype=torch.uint8, generator=gen),
                "clip_name": "GT",
                "sample_id": "0002",
            },
        ]

        metrics = evaluator.evaluate(nn.Identity(), dataset, compute_tof=True)
        assert metrics["tof"] is not None
        assert np.isfinite(metrics["tof"])
        assert metrics["tof"] == 0.0
        assert metrics["num_samples"] == 2
    finally:
        if stubbed_varlen_conv:
            if not had_evaluator:
                sys.modules.pop("LiveST.Engine.evaluator", None)
            if not had_collator:
                sys.modules.pop("LiveST.Data.collator", None)


def test_evaluate_baseline_predictor_streaming_tof_with_clip_name(monkeypatch: Any) -> None:
    """Verify baseline evaluator uses clip_name, handles shape changes without crashing, and passes crop_border."""
    captured_borders: list[int] = []

    class _FakeLPIPS:
        def __init__(self, net: str = "alex", device: Any = "cpu") -> None:
            self.net = net
            self.device = device

        def __call__(self, pred: torch.Tensor, target: torch.Tensor, crop_border: int = 0) -> float:
            captured_borders.append(int(crop_border))
            return 0.123

    import Benchmark.baselines as baselines_mod

    monkeypatch.setattr(baselines_mod, "LPIPSMetric", _FakeLPIPS)

    gen = torch.Generator().manual_seed(9)
    dataset = [
        {
            "im1": torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8, generator=gen),
            "im2": torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8, generator=gen),
            "im3": torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8, generator=gen),
            "clip_name": "GT",
            "sample_id": "calendar_0001",
        },
        {
            "im1": torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8, generator=gen),
            "im2": torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8, generator=gen),
            "im3": torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8, generator=gen),
            "clip_name": "GT",
            "sample_id": "calendar_0002",
        },
        {
            "im1": torch.randint(0, 256, (3, 48, 80), dtype=torch.uint8, generator=gen),
            "im2": torch.randint(0, 256, (3, 48, 80), dtype=torch.uint8, generator=gen),
            "im3": torch.randint(0, 256, (3, 48, 80), dtype=torch.uint8, generator=gen),
            "clip_name": "walk",
            "sample_id": "walk_0001",
        },
    ]

    def _identity_predictor(sample: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            sample["im1"].float() / 255.0,
            sample["im2"].float() / 255.0,
            sample["im3"].float() / 255.0,
        )

    result = evaluate_baseline_predictor(
        name="IdentityTest",
        predictor=_identity_predictor,
        dataset=dataset,
        crop_border=4,
        use_y_channel=True,
        compute_lpips=True,
        compute_tof=True,
        device="cpu",
        warmup=0,
        iters=1,
    )
    assert result["tof"] is not None
    assert np.isfinite(result["tof"])
    assert result["tof"] == 0.0
    assert abs(result["lpips"] - 0.123) < 1e-6
    assert captured_borders == [4, 4, 4]


def test_preprocess_vid4_uses_parent_dir_for_generic_subfolders(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify preprocess_vid4 resolves clip_name to parent folder when frames live under GT/HR."""
    zip_path = tmp_path / "Vid4.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for folder, shape in (("calendar/GT", (32, 32, 3)), ("foliage", (24, 40, 3))):
            for idx in range(7):
                arr = np.full(shape, idx * 30 % 255, dtype=np.uint8)
                img_path = tmp_path / f"tmp_{idx}.png"
                Image.fromarray(arr, mode="RGB").save(img_path)
                zf.write(img_path, arcname=f"{folder}/{idx:04d}.png")
                img_path.unlink()

    monkeypatch.setattr(preprocessing, "hf_hub_download", lambda **kwargs: str(zip_path))

    out_dir = tmp_path / "vid4_out"
    manifest = preprocessing.preprocess_vid4(out_dir=str(out_dir), temp_dir=str(tmp_path / "tmp"))
    assert manifest["num_samples"] > 0

    table = pq.read_table(out_dir / "vid4.parquet")
    clip_names = set(table.column("clip_name").to_pylist())
    assert clip_names == {"calendar", "foliage"}
    assert "GT" not in clip_names


def test_sync_run_artifacts_dry_run_filters_heavy_files(tmp_path: Path) -> None:
    """Verify sync_run_artifacts excludes checkpoints/parquet and writes manifest JSON cleanly."""
    assets_dir = tmp_path / "Assets" / "test_r10"
    logs_dir = tmp_path / "Logs" / "test_r10"
    assets_dir.mkdir(parents=True)
    logs_dir.mkdir(parents=True)

    (assets_dir / "metrics.json").write_text('{"psnr": 30.1}', encoding="utf-8")
    (assets_dir / "curve.png").write_bytes(b"png")
    (assets_dir / "model.safetensors").write_bytes(b"heavy")
    (assets_dir / "state.pt").write_bytes(b"heavy")
    (assets_dir / "data.parquet").write_bytes(b"heavy")
    (logs_dir / "train.log").write_text("step=1 loss=0.1\n", encoding="utf-8")
    (logs_dir / "cache.pyc").write_bytes(b"pyc")

    manifest_out = tmp_path / "manifest.json"
    cfg = ExperimentConfig()
    report = sync_run_artifacts(
        cfg=cfg,
        run_name="test_r10",
        include_dirs=[assets_dir, logs_dir],
        hf_prefix="smoke",
        manifest_out=manifest_out,
        dry_run=True,
    )

    assert report["file_count"] == 3
    assert report["full_remote_base"] == "smoke/runs/test_r10"
    assert report["uploaded_dirs"] == []
    assert manifest_out.is_file()

    manifest = json.loads(manifest_out.read_text(encoding="utf-8"))
    listed_paths = {entry["path"] for entry in manifest["files"]}
    assert listed_paths == {"metrics.json", "curve.png", "train.log"}
    assert "model.safetensors" not in listed_paths
    assert "state.pt" not in listed_paths
    assert "data.parquet" not in listed_paths
    assert "cache.pyc" not in listed_paths


# --- Round 11: balanced decoder / aux init defaults (AST-based, no CUDA wheels needed) ---
def _class_init_defaults(path: Path, class_name: str) -> dict[str, Any]:
    """Return {arg_name: literal_default} of `class_name.__init__` parsed via AST."""
    import ast

    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "__init__":
                    args = fn.args.args[-len(fn.args.defaults):]
                    return {a.arg: ast.literal_eval(d) for a, d in zip(args, fn.args.defaults)}
    raise AssertionError(f"{class_name}.__init__ not found in {path}")


def test_round11_balanced_decoder_and_aux_init_defaults() -> None:
    import ast

    root = Path(__file__).resolve().parents[1]
    dec_path = root / "LiveST" / "Modules" / "decoder.py"
    dec = _class_init_defaults(dec_path, "VarlenSharedDecoder")
    assert dec["final_init_scale"] == 0.2
    assert dec["res_scale_init"] == 1.0
    aux = _class_init_defaults(dec_path, "AuxLRHead")
    assert aux["init_scale"] == 0.2
    assert aux["res_scale_init"] == 1.0

    # aux_enc_head in LiteSTK must be built with init_scale=0.5
    tree = ast.parse((root / "LiveST" / "Models" / "litest_k.py").read_text())
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "AuxLRHead":
            kw = {k.arg: k.value for k in node.keywords}
            if "use_aux_enc_head" in ast.dump(node):
                continue
            if isinstance(kw.get("init_scale"), ast.Constant) and kw["init_scale"].value == 0.5:
                found = True
    assert found, "aux_enc_head init_scale=0.5 not found in LiteSTK"
