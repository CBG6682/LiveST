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


# --- Round 12: balanced decoder / aux / interpolator / YAML defaults (AST-based, no CUDA wheels needed) ---
def _class_init_defaults(path: Path, class_name: str) -> dict[str, Any]:
    """Return {arg_name: literal_default} of `class_name.__init__` parsed via AST."""
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "__init__":
                    args = fn.args.args[-len(fn.args.defaults):]
                    return {a.arg: ast.literal_eval(d) for a, d in zip(args, fn.args.defaults)}
    raise AssertionError(f"{class_name}.__init__ not found in {path}")


def test_round12_defaults_and_arch_wiring() -> None:
    """Verify Round 12 init defaults, 16-ch mid_bic_conv, 3*dim q_fuse, and YAML flags."""
    import ast

    import yaml

    root = Path(__file__).resolve().parents[1]
    dec_path = root / "LiveST" / "Modules" / "decoder.py"
    dec = _class_init_defaults(dec_path, "VarlenSharedDecoder")
    assert dec["final_init_scale"] == 0.03
    assert dec["res_scale_init"] == 0.1
    aux = _class_init_defaults(dec_path, "AuxLRHead")
    assert aux["init_scale"] == 0.03
    assert aux["res_scale_init"] == 0.1

    # Verify mid_bic_conv uses 16 output channels per HR pixel (16*16 for r4, 4*16 for r2_x2/B).
    dec_tree = ast.parse(dec_path.read_text(encoding="utf-8"))
    mid_bic_out_exprs: list[str] = []
    for node in ast.walk(dec_tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Attribute)
            and node.targets[0].attr == "mid_bic_conv"
            and isinstance(node.value, ast.Call)
            and len(node.value.args) >= 2
        ):
            mid_bic_out_exprs.append(ast.unparse(node.value.args[1]))
    assert set(mid_bic_out_exprs) == {"16 * 16", "4 * 16"}, (
        f"Unexpected mid_bic_conv out_channels expressions: {mid_bic_out_exprs}"
    )

    # Verify VarlenTemporalInterpolator.q_fuse takes [f_t, f_t1, f_t1 - f_t] (3 * self.dim).
    interp_tree = ast.parse((root / "LiveST" / "Modules" / "interpolator.py").read_text(encoding="utf-8"))
    q_fuse_in_exprs: list[str] = []
    for node in ast.walk(interp_tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Attribute)
            and node.targets[0].attr == "q_fuse"
            and isinstance(node.value, ast.Call)
            and len(node.value.args) >= 1
        ):
            q_fuse_in_exprs.append(ast.unparse(node.value.args[0]))
    assert q_fuse_in_exprs == ["3 * self.dim"], f"Unexpected q_fuse input exprs: {q_fuse_in_exprs}"

    # Verify aux_enc_head in LiteSTK uses Round 12 conservative init (0.03 / 0.1).
    litest_tree = ast.parse((root / "LiveST" / "Models" / "litest_k.py").read_text(encoding="utf-8"))
    found_aux_enc = False
    for node in ast.walk(litest_tree):
        target = None
        if isinstance(node, ast.AnnAssign):
            target = node.target
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        if (
            target is not None
            and isinstance(target, ast.Attribute)
            and target.attr == "aux_enc_head"
            and isinstance(node.value, ast.IfExp)
        ):
            call = node.value.body
            if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "AuxLRHead":
                kw = {k.arg: k.value for k in call.keywords}
                found_aux_enc = (
                    isinstance(kw.get("init_scale"), ast.Constant)
                    and kw["init_scale"].value == 0.03
                    and isinstance(kw.get("res_scale_init"), ast.Constant)
                    and kw["res_scale_init"].value == 0.1
                )
    assert found_aux_enc, "aux_enc_head init_scale=0.03, res_scale_init=0.1 not found in LiteSTK"

    # Verify ModelConfig default and base YAML configs disable aux_enc_head by default.
    assert ModelConfig().use_aux_enc_head is False
    for yaml_name in ("base_track_a.yaml", "base_track_b.yaml"):
        cfg_raw = yaml.safe_load((root / "Configs" / yaml_name).read_text(encoding="utf-8"))
        assert cfg_raw["model"]["use_aux_enc_head"] is False, f"{yaml_name} must disable use_aux_enc_head"
        assert float(cfg_raw["train"]["w_aux_enc"]) == 0.0, f"{yaml_name} must set w_aux_enc=0.0"


def test_varlen_edge_fft_losses_zero_sync_precomputed_lists(monkeypatch: Any) -> None:
    """Verify edge and FFT losses skip Tensor.tolist() when cu_list/hw_list are precomputed."""
    edge_crit = VarlenMultiScaleEdgeLoss(eps=1e-3, scales=2)
    fft_crit = VarlenFFTLoss(eps=1e-3)
    pred, target, cu, hw = _pack_synthetic_batch([(8, 8), (6, 10)], patch_size=4, dtype=torch.float16, seed=12)

    cu_list = tuple(int(v) for v in cu.tolist())
    hw_list = tuple((int(h), int(w)) for h, w in hw.tolist())

    with torch.no_grad():
        ref_edge = edge_crit(pred, target, cu, hw, patch_size=4)
        ref_fft = fft_crit(pred, target, cu, hw, patch_size=4)

    def _forbid_tolist(self: torch.Tensor) -> Any:
        raise AssertionError("Unexpected Tensor.tolist() sync with precomputed cu_list/hw_list")

    monkeypatch.setattr(torch.Tensor, "tolist", _forbid_tolist)
    loss_edge = edge_crit(pred, target, cu, hw, patch_size=4, cu_list=cu_list, hw_list=hw_list)
    loss_fft = fft_crit(pred, target, cu, hw, patch_size=4, cu_list=cu_list, hw_list=hw_list)
    monkeypatch.undo()

    assert torch.allclose(loss_edge, ref_edge, atol=0.0, rtol=0.0)
    assert torch.allclose(loss_fft, ref_fft, atol=0.0, rtol=0.0)
    (loss_edge + loss_fft).backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_trainer_stage2_no_resume_clears_stale_and_warm_starts_stage1_best(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Verify STVSRTrainer Stage 2 with resume=False wipes stale local slots and warm-starts stage1/best."""
    stubbed_varlen_conv = "varlen_convolution" not in sys.modules
    had_trainer = "LiveST.Engine.trainer" in sys.modules
    had_evaluator = "LiveST.Engine.evaluator" in sys.modules
    had_collator = "LiveST.Data.collator" in sys.modules
    if stubbed_varlen_conv:
        stub = types.ModuleType("varlen_convolution")
        stub.images_to_varlen_patches = lambda *args, **kwargs: None  # type: ignore[attr-defined]
        stub.varlen_patches_to_images = lambda *args, **kwargs: []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "varlen_convolution", stub)

    try:
        from LiveST.Engine.checkpoint import CheckpointManager, ModelEMA

        trainer_mod = importlib.import_module("LiveST.Engine.trainer")

        def _make_model(fill: float) -> nn.Module:
            m = nn.Linear(4, 4)
            with torch.no_grad():
                m.weight.fill_(fill)
                m.bias.fill_(fill * 0.5)
            return m

        # Stage 1 best: diverge raw model (2.0) vs EMA (1.0) so warm-start must pick EMA.
        stage1_dir = tmp_path / "run" / "stage1"
        s1_mgr = CheckpointManager(local_dir=stage1_dir)
        s1_model = _make_model(1.0)
        s1_ema = ModelEMA(s1_model, decay=0.999, warmup=True)
        s1_ema.update(s1_model)
        with torch.no_grad():
            s1_model.weight.fill_(2.0)
            s1_model.bias.fill_(2.0)
        s1_mgr.save(
            slot="best",
            model=s1_model,
            ema=s1_ema,
            step=50,
            epoch=3,
            best_metric=30.5,
            history=[{"step": 50.0, "val_psnr": 30.5}],
            sync_hf=False,
        )

        # Populate stale Stage 2 slots that must be deleted when resume=False.
        stage2_dir = tmp_path / "run" / "stage2"
        s2_mgr = CheckpointManager(local_dir=stage2_dir)
        stale_model = _make_model(9.0)
        for stale_slot in ("last", "best", "step_000100"):
            s2_mgr.save(slot=stale_slot, model=stale_model, step=100, epoch=5, best_metric=99.0, sync_hf=False)
        stale_done = stage2_dir / "done.json"
        stale_done.write_text('{"completed": true}', encoding="utf-8")

        cfg = ExperimentConfig()
        cfg.train.resume = False
        cfg.hf.enabled = False
        s2_model = _make_model(-3.0)
        trainer = trainer_mod.STVSRTrainer(
            cfg=cfg,
            model=s2_model,
            ckpt_manager=s2_mgr,
            stage=2,
            device="cpu",
        )

        loaded = trainer._maybe_resume(prev_stage_local_dir=stage1_dir)
        assert loaded is True
        assert trainer.step == 0
        assert trainer.epoch == 0
        assert trainer.best_metric == -float("inf")
        assert trainer.history == []
        assert len(trainer.optimizer.state) == 0

        for stale_name in ("last", "best", "step_000100", "done.json"):
            assert not (stage2_dir / stale_name).exists(), f"Stale Stage 2 entry not cleared: {stale_name}"
        assert (stage1_dir / "best" / "model.safetensors").is_file()
        assert (stage1_dir / "best" / "ema.safetensors").is_file()

        for k, v in s1_ema.module.state_dict().items():
            assert torch.allclose(s2_model.state_dict()[k], v, atol=0.0)
            assert torch.allclose(trainer.ema.module.state_dict()[k], v, atol=0.0)
    finally:
        if stubbed_varlen_conv:
            if not had_trainer:
                sys.modules.pop("LiveST.Engine.trainer", None)
            if not had_evaluator:
                sys.modules.pop("LiveST.Engine.evaluator", None)
            if not had_collator:
                sys.modules.pop("LiveST.Data.collator", None)


# --- Round 13: pre-demo Stage 2 val schedule, --require-prev-done, infer.py HF pull, and demo.ipynb ---
def _cli_flag_names(path: Path) -> set[str]:
    """Extract literal CLI flag strings passed as the first arg to `add_argument(...)`."""
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    flags: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            flags.add(node.args[0].value)
    return flags


def _defined_function_names(path: Path) -> set[str]:
    """Return top-level function names defined in a Python file."""
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}


def test_round13_pre_demo_config_cli_and_notebook() -> None:
    """Verify Round 13 config defaults, YAML files, CLI flags, and demo.ipynb wiring."""
    import yaml

    from LiveST.Utils.config import TrainConfig

    assert TrainConfig().val_every_steps_stage2 == 500
    assert TrainConfig().budget_hours == 9.5

    root = Path(__file__).resolve().parents[1]
    for yaml_name in ("base_track_a.yaml", "base_track_b.yaml"):
        cfg_raw = yaml.safe_load((root / "Configs" / yaml_name).read_text(encoding="utf-8"))
        assert cfg_raw["train"]["val_every_steps"] == 2000, yaml_name
        assert cfg_raw["train"]["val_every_steps_stage2"] == 500, yaml_name
        assert float(cfg_raw["train"]["budget_hours"]) == 9.5, yaml_name

    smoke_raw = yaml.safe_load((root / "Configs" / "smoke.yaml").read_text(encoding="utf-8"))
    assert smoke_raw["train"]["val_every_steps"] == 25
    assert smoke_raw["train"]["val_every_steps_stage2"] == 20

    train_py = root / "Scripts" / "train.py"
    assert "--require-prev-done" in _cli_flag_names(train_py)
    assert "_prev_stage_is_done" in _defined_function_names(train_py)

    infer_py = root / "Scripts" / "infer.py"
    infer_flags = _cli_flag_names(infer_py)
    assert "--hf-ckpt-rel" in infer_flags
    assert "--set" in infer_flags
    infer_funcs = _defined_function_names(infer_py)
    assert "_parse_overrides" in infer_funcs
    assert "_strip_hf_prefix" in infer_funcs

    nb = json.loads((root / "demo.ipynb").read_text(encoding="utf-8"))
    cell_sources = ["".join(cell["source"]) for cell in nb["cells"]]
    full_src = "\n".join(cell_sources)
    assert "6k steps" not in full_src
    assert "3k steps" in full_src
    assert "val every 500 steps" in full_src
    assert "--require-prev-done" in full_src
    assert "--hf-ckpt-rel checkpoints/track_a/small/track_a_small_v2/stage2/best" in full_src
    upload_lines = [line for line in full_src.splitlines() if "hf_sync.py upload" in line]
    assert upload_lines and any("Configs/base_track_a.yaml" in line for line in upload_lines)


def test_trainer_stage2_val_schedule_and_final_step_validation(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Verify STVSRTrainer Stage 2 validates on val_every_steps_stage2 and always at target_steps."""
    import math

    stubbed_varlen_conv = "varlen_convolution" not in sys.modules
    had_trainer = "LiveST.Engine.trainer" in sys.modules
    had_evaluator = "LiveST.Engine.evaluator" in sys.modules
    had_collator = "LiveST.Data.collator" in sys.modules
    if stubbed_varlen_conv:
        stub = types.ModuleType("varlen_convolution")
        stub.images_to_varlen_patches = lambda *args, **kwargs: None  # type: ignore[attr-defined]
        stub.varlen_patches_to_images = lambda *args, **kwargs: []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "varlen_convolution", stub)

    try:
        from LiveST.Engine.checkpoint import CheckpointManager

        trainer_mod = importlib.import_module("LiveST.Engine.trainer")

        def _run_case(
            case_name: str,
            val_every_steps: int,
            val_every_steps_stage2: int,
        ) -> tuple[list[int], dict[str, Any], Path]:
            cfg = ExperimentConfig()
            cfg.train.resume = False
            cfg.hf.enabled = False
            cfg.train.stage2_steps = 5
            cfg.train.val_every_steps = val_every_steps
            cfg.train.val_every_steps_stage2 = val_every_steps_stage2
            cfg.train.ckpt_every_steps = 0
            cfg.train.log_every_steps = 10
            cfg.train.budget_hours = 1.0
            cfg.data.pin_memory = False

            stage2_dir = tmp_path / case_name / "stage2"
            ckpt_mgr = CheckpointManager(local_dir=stage2_dir)
            val_steps: list[int] = []
            trainer_holder: dict[str, Any] = {}

            class _FakeEvaluator:
                def evaluate(
                    self,
                    model: nn.Module,
                    dataset: Any,
                    max_samples: int | None = None,
                    compute_tof: bool = False,
                ) -> dict[str, float]:
                    del model, dataset, max_samples, compute_tof
                    cur_step = int(trainer_holder["trainer"].step)
                    val_steps.append(cur_step)
                    return {
                        "psnr_center": 30.0 + float(cur_step) * 0.1,
                        "ssim_center": 0.9,
                        "psnr_endpoints": 31.0,
                    }

            trainer = trainer_mod.STVSRTrainer(
                cfg=cfg,
                model=nn.Linear(4, 4),
                ckpt_manager=ckpt_mgr,
                stage=2,
                device="cpu",
                evaluator=_FakeEvaluator(),
            )
            trainer_holder["trainer"] = trainer
            trainer.criterion = lambda out, batch, stage=2: (  # type: ignore[assignment]
                out.pow(2).mean(),
                {"loss_total": float(out.pow(2).mean().detach().item())},
            )
            loader = [torch.ones(2, 4) for _ in range(6)]
            summary = trainer.fit(train_loader=loader, val_dataset=[{"id": 0}], max_steps=5)
            return val_steps, summary, stage2_dir

        # Case 1: Stage 2 uses val_every_steps_stage2=3 and also validates at target_steps=5.
        steps_s2, summary_s2, dir_s2 = _run_case("s2_override", val_every_steps=2000, val_every_steps_stage2=3)
        assert steps_s2 == [3, 5]
        assert summary_s2["step"] == 5
        assert summary_s2["completed"] is True
        assert summary_s2["best_metric"] is not None and math.isfinite(summary_s2["best_metric"])
        assert (dir_s2 / "best" / "model.safetensors").is_file()

        # Case 2: Backward compatibility when val_every_steps=2 < val_every_steps_stage2=500.
        steps_compat, summary_compat, dir_compat = _run_case("s2_compat", val_every_steps=2, val_every_steps_stage2=500)
        assert steps_compat == [2, 4, 5]
        assert summary_compat["step"] == 5
        assert summary_compat["completed"] is True
        assert summary_compat["best_metric"] is not None and math.isfinite(summary_compat["best_metric"])
        assert (dir_compat / "best" / "model.safetensors").is_file()
    finally:
        if stubbed_varlen_conv:
            if not had_trainer:
                sys.modules.pop("LiveST.Engine.trainer", None)
            if not had_evaluator:
                sys.modules.pop("LiveST.Engine.evaluator", None)
            if not had_collator:
                sys.modules.pop("LiveST.Data.collator", None)
