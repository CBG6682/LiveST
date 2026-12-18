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
