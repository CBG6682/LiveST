"""Unit tests for CheckpointManager, ModelEMA, and RNG/step resume determinism."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from LiveST.Engine.checkpoint import CheckpointManager, ModelEMA


class _TinyDummyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def test_checkpoint_save_load_rng_and_step(tmp_path: Path) -> None:
    """Verify save/load restores exact model weights, EMA, optimizer, step, and RNG streams."""
    torch.manual_seed(123)
    np.random.seed(123)
    random.seed(123)

    model = _TinyDummyModel()
    ema = ModelEMA(model, decay=0.99)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # Advance model and optimizer state.
    x = torch.randn(4, 16)
    loss = model(x).pow(2).mean()
    loss.backward()
    optimizer.step()
    scheduler.step()
    ema.update(model)

    sample_history = [
        {"step": 10.0, "loss_total": 0.42, "val_psnr_center": 28.1},
        {"step": 42.0, "loss_total": 0.25, "val_psnr_center": 28.75},
    ]
    mgr = CheckpointManager(local_dir=tmp_path / "ckpt")
    mgr.save(
        slot="last",
        model=model,
        ema=ema,
        optimizer=optimizer,
        scheduler=scheduler,
        step=42,
        epoch=3,
        best_metric=28.75,
        sampler_state={"epoch": 3, "offset": 12},
        history=sample_history,
        sync_hf=False,
    )

    # Sample expected next random draws immediately after saving.
    exp_py = random.random()
    exp_np = float(np.random.rand())
    exp_pt = torch.rand(4)

    # Create fresh instances and corrupt RNG state before restoring.
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)

    model_r = _TinyDummyModel()
    ema_r = ModelEMA(model_r, decay=0.99)
    opt_r = torch.optim.AdamW(model_r.parameters(), lr=1e-3)
    sched_r = torch.optim.lr_scheduler.StepLR(opt_r, step_size=5, gamma=0.5)

    state = mgr.load(
        model=model_r,
        ema=ema_r,
        optimizer=opt_r,
        scheduler=sched_r,
        slot="last",
        resume=True,
        restore_optimizer=True,
        restore_rng=True,
    )

    assert state["loaded"] is True
    assert state["step"] == 42
    assert state["epoch"] == 3
    assert state["best_metric"] == 28.75
    assert state["sampler"] == {"epoch": 3, "offset": 12}
    assert state["history"] == sample_history

    for k, v in model.state_dict().items():
        assert torch.allclose(v, model_r.state_dict()[k], atol=0.0)
    for k, v in ema.module.state_dict().items():
        assert torch.allclose(v, ema_r.module.state_dict()[k], atol=0.0)

    assert random.random() == exp_py
    assert float(np.random.rand()) == exp_np
    assert torch.allclose(torch.rand(4), exp_pt, atol=0.0)


def test_checkpoint_resume_false_skips_existing(tmp_path: Path) -> None:
    """Verify resume=False ignores existing checkpoints cleanly."""
    model = _TinyDummyModel()
    mgr = CheckpointManager(local_dir=tmp_path / "ckpt")
    mgr.save(slot="last", model=model, step=10, sync_hf=False)

    model_fresh = _TinyDummyModel()
    state = mgr.load(model=model_fresh, slot="last", resume=False)
    assert state["loaded"] is False
    assert state["step"] == 0


def test_ema_warmup_decay_and_num_updates_persistence(tmp_path: Path) -> None:
    """Verify EMA warmup decay increases with updates and persists via CheckpointManager."""
    torch.manual_seed(7)
    model = _TinyDummyModel()
    ema = ModelEMA(model, decay=0.999, warmup=True)

    decays: list[float] = []
    for _ in range(5):
        decays.append(ema.effective_decay())
        with torch.no_grad():
            for param in model.parameters():
                param.add_(0.01)
        ema.update(model)

    assert ema.num_updates == 5
    assert all(decays[i] < decays[i + 1] for i in range(len(decays) - 1))
    assert decays[0] < 0.2

    mgr = CheckpointManager(local_dir=tmp_path / "ckpt_ema")
    mgr.save(slot="last", model=model, ema=ema, step=5, epoch=1, sync_hf=False)

    model_r = _TinyDummyModel()
    ema_r = ModelEMA(model_r, decay=0.999, warmup=True)
    state = mgr.load(
        model=model_r,
        ema=ema_r,
        slot="last",
        resume=True,
        restore_optimizer=True,
        restore_rng=False,
    )

    assert state["loaded"] is True
    assert ema_r.num_updates == 5
    assert ema_r.effective_decay() == ema.effective_decay()


def test_stage2_warm_start_isolates_prev_stage_local_dir(tmp_path: Path) -> None:
    """Verify Stage 2 warm-start loads stage1/best without touching stage2/best."""
    torch.manual_seed(11)
    stage1_model = _TinyDummyModel()
    stage1_ema = ModelEMA(stage1_model, decay=0.999, warmup=True)
    stage1_opt = torch.optim.AdamW(stage1_model.parameters(), lr=1e-3)
    for _ in range(3):
        stage1_ema.update(stage1_model)
    # Diverge raw model weights from EMA weights to verify warm-start prefers ema.safetensors.
    with torch.no_grad():
        for param in stage1_model.parameters():
            param.add_(1.0)

    stage1_dir = tmp_path / "run" / "stage1"
    stage1_mgr = CheckpointManager(local_dir=stage1_dir)
    stage1_mgr.save(
        slot="best",
        model=stage1_model,
        ema=stage1_ema,
        optimizer=stage1_opt,
        step=25,
        epoch=2,
        best_metric=29.5,
        history=[{"step": 25.0, "val_psnr_center": 29.5}],
        sync_hf=False,
    )

    stage2_dir = tmp_path / "run" / "stage2"
    stage2_mgr = CheckpointManager(local_dir=stage2_dir)
    stage2_model = _TinyDummyModel()
    stage2_ema = ModelEMA(stage2_model, decay=0.999, warmup=True)
    stage2_ema.num_updates = 9

    state = stage2_mgr.load(
        model=stage2_model,
        ema=stage2_ema,
        slot="best",
        resume=True,
        restore_optimizer=False,
        restore_rng=False,
        prev_stage_local_dir=stage1_dir,
    )

    assert state["loaded"] is True
    assert Path(state["source"]) == stage1_dir / "best"
    assert not (stage2_dir / "best").exists()
    assert stage2_ema.num_updates == 3
    assert state["history"] is None

    for k, v in stage1_ema.module.state_dict().items():
        assert torch.allclose(v, stage2_model.state_dict()[k], atol=0.0)
        assert torch.allclose(v, stage2_ema.module.state_dict()[k], atol=0.0)
