"""Model EMA and full-state checkpoint manager with optional HuggingFace Hub sync."""

from __future__ import annotations

import copy
import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from LiveST.Utils.hf_sync import HFStorageManager


class ModelEMA:
    """Exponential moving average tracker for model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.999, warmup: bool = True) -> None:
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.num_updates: int = 0
        self.module = copy.deepcopy(model)
        self.module.eval()
        for param in self.module.parameters():
            param.requires_grad_(False)

    def effective_decay(self) -> float:
        """Return warmed-up EMA decay `min(decay, (1 + num_updates) / (10 + num_updates))` when enabled."""
        if not self.warmup:
            return self.decay
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update EMA parameters and buffers from `model`."""
        d = self.effective_decay()
        ema_state = self.module.state_dict()
        model_state = model.state_dict()
        for key, ema_val in ema_state.items():
            src_val = model_state[key].detach()
            if ema_val.is_floating_point():
                ema_val.mul_(d).add_(src_val.to(device=ema_val.device, dtype=ema_val.dtype), alpha=1.0 - d)
            else:
                ema_val.copy_(src_val.to(device=ema_val.device, dtype=ema_val.dtype))
        self.num_updates += 1

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.module.state_dict().items()}

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.module.load_state_dict(state_dict, strict=True)


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and CUDA RNG states."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    """Restore previously captured RNG states safely."""
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        cuda_states = [s.cpu() for s in state["cuda"]]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


class CheckpointManager:
    """Save/load `model.safetensors`, `ema.safetensors`, and `trainer_state.pt` with HF sync."""

    def __init__(
        self,
        local_dir: str | Path,
        hf_manager: HFStorageManager | None = None,
        stage_rel_dir: str = "",
    ) -> None:
        self.local_dir = Path(local_dir)
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.hf = hf_manager
        self.stage_rel_dir = stage_rel_dir.strip("/")

    def clear_local_stage(self) -> None:
        """Remove local checkpoints and completion markers inside `self.local_dir` only."""
        if not self.local_dir.exists():
            return
        for entry in list(self.local_dir.iterdir()):
            name = entry.name
            if name in ("best", "last", "_prev_stage_init") or name.startswith("step_"):
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
            elif name == "done.json" and (entry.is_file() or entry.is_symlink()):
                entry.unlink()

    def _slot_dir(self, slot: str) -> Path:
        slot_path = self.local_dir / slot
        slot_path.mkdir(parents=True, exist_ok=True)
        return slot_path

    def save(
        self,
        slot: str,
        model: nn.Module,
        ema: ModelEMA | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        scaler: Any | None = None,
        step: int = 0,
        epoch: int = 0,
        best_metric: float = -float("inf"),
        sampler_state: dict[str, Any] | None = None,
        history: list[dict[str, float]] | None = None,
        extra: dict[str, Any] | None = None,
        sync_hf: bool = False,
        resume_flag: bool = True,
    ) -> Path:
        """Persist model weights, EMA weights, and full trainer state to `local_dir/slot`."""
        slot_dir = self._slot_dir(slot)

        model_sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        save_file(model_sd, str(slot_dir / "model.safetensors"))

        if ema is not None:
            ema_sd = {k: v.detach().cpu().contiguous() for k, v in ema.module.state_dict().items()}
            save_file(ema_sd, str(slot_dir / "ema.safetensors"))

        trainer_state: dict[str, Any] = {
            "step": int(step),
            "epoch": int(epoch),
            "best_metric": float(best_metric),
            "rng_state": capture_rng_state(),
        }
        if optimizer is not None:
            trainer_state["optimizer"] = optimizer.state_dict()
        if scheduler is not None:
            trainer_state["scheduler"] = scheduler.state_dict()
        if scaler is not None:
            trainer_state["scaler"] = scaler.state_dict()
        if sampler_state is not None:
            trainer_state["sampler"] = sampler_state
        if ema is not None:
            trainer_state["ema_num_updates"] = int(ema.num_updates)
        if history is not None:
            trainer_state["history"] = history
        if extra:
            trainer_state["extra"] = extra

        torch.save(trainer_state, slot_dir / "trainer_state.pt")

        meta = {
            "slot": slot,
            "step": int(step),
            "epoch": int(epoch),
            "best_metric": float(best_metric),
        }
        with (slot_dir / "meta.json").open("w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)

        if sync_hf and self.hf is not None and self.hf.enabled and self.stage_rel_dir:
            self.hf.upload_checkpoint(
                local_dir=slot_dir,
                stage_rel_dir=self.stage_rel_dir,
                slot=slot,
                resume=resume_flag,
            )

        return slot_dir

    def load(
        self,
        model: nn.Module,
        ema: ModelEMA | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        scaler: Any | None = None,
        slot: str = "last",
        resume: bool = True,
        restore_optimizer: bool = True,
        restore_rng: bool = True,
        prev_stage_rel_dir: str | None = None,
        prev_stage_local_dir: str | Path | None = None,
        warm_start_only: bool = False,
    ) -> dict[str, Any]:
        """Load checkpoint from local disk or HuggingFace Hub following `resume` semantics.

        When `warm_start_only=True`, current-stage slots are bypassed and only `prev_stage_*` is checked.
        Returns a dict containing `loaded` (bool), `step`, `epoch`, `best_metric`, `sampler`, and `history`.
        """
        result: dict[str, Any] = {
            "loaded": False,
            "source": None,
            "step": 0,
            "epoch": 0,
            "best_metric": -float("inf"),
            "sampler": None,
            "history": None,
        }
        if not resume:
            return result

        ckpt_dir = self.local_dir / slot
        is_prev_stage = False
        has_local_slot = (not warm_start_only) and (ckpt_dir / "model.safetensors").is_file()
        if not has_local_slot:
            downloaded = False
            if (
                not warm_start_only
                and self.hf is not None
                and self.hf.enabled
                and self.stage_rel_dir
            ):
                downloaded = self.hf.download_checkpoint(
                    stage_rel_dir=self.stage_rel_dir,
                    local_dir=ckpt_dir,
                    resume=True,
                    prefer=slot,
                    prev_stage_rel_dir=None,
                )

            if not downloaded:
                prev_local_candidate = (
                    Path(prev_stage_local_dir) / slot if prev_stage_local_dir is not None else None
                )
                if prev_local_candidate is not None and (prev_local_candidate / "model.safetensors").is_file():
                    ckpt_dir = prev_local_candidate
                    is_prev_stage = True
                elif (
                    prev_stage_rel_dir
                    and self.hf is not None
                    and self.hf.enabled
                ):
                    init_dir = self.local_dir / "_prev_stage_init"
                    prev_downloaded = self.hf.download_checkpoint(
                        stage_rel_dir=prev_stage_rel_dir,
                        local_dir=init_dir,
                        resume=True,
                        prefer=slot,
                        prev_stage_rel_dir=None,
                    )
                    if prev_downloaded and (init_dir / "model.safetensors").is_file():
                        ckpt_dir = init_dir
                        is_prev_stage = True
                    else:
                        return result
                else:
                    return result

        model_path = ckpt_dir / "model.safetensors"
        if not model_path.is_file():
            return result

        ema_path = ckpt_dir / "ema.safetensors"
        if is_prev_stage and ema_path.is_file():
            # Warm-start from EMA weights to match the checkpoint selected on EMA.
            ema_sd = load_file(str(ema_path), device="cpu")
            model.load_state_dict(ema_sd, strict=True)
            if ema is not None:
                ema.load_state_dict(ema_sd)
        else:
            model_sd = load_file(str(model_path), device="cpu")
            model.load_state_dict(model_sd, strict=True)
            if ema is not None and ema_path.is_file():
                ema_sd = load_file(str(ema_path), device="cpu")
                ema.load_state_dict(ema_sd)

        effective_restore_optimizer = restore_optimizer and not is_prev_stage

        state_path = ckpt_dir / "trainer_state.pt"
        if state_path.is_file():
            state = torch.load(state_path, map_location="cpu", weights_only=False)
            result["step"] = int(state.get("step", 0))
            result["epoch"] = int(state.get("epoch", 0))
            result["best_metric"] = float(state.get("best_metric", -float("inf")))
            result["sampler"] = state.get("sampler")
            result["history"] = None if is_prev_stage else state.get("history")

            if effective_restore_optimizer:
                if optimizer is not None and "optimizer" in state:
                    optimizer.load_state_dict(state["optimizer"])
                if scheduler is not None and "scheduler" in state:
                    scheduler.load_state_dict(state["scheduler"])
                if scaler is not None and "scaler" in state:
                    scaler.load_state_dict(state["scaler"])
                if ema is not None:
                    ema.num_updates = int(state.get("ema_num_updates", 0))
            elif ema is not None and is_prev_stage:
                ema.num_updates = int(state.get("ema_num_updates", 1000))

            if restore_rng:
                restore_rng_state(state.get("rng_state"))
        elif ema is not None and is_prev_stage:
            ema.num_updates = 1000

        result["loaded"] = True
        result["source"] = str(ckpt_dir)
        return result

    def mark_stage_done(self, summary: dict[str, Any], sync_hf: bool = True) -> Path:
        """Write `done.json` under the stage directory and optionally upload it to HF."""
        done_path = self.local_dir / "done.json"
        with done_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        if sync_hf and self.hf is not None and self.hf.enabled and self.stage_rel_dir:
            self.hf.upload_file(
                done_path,
                f"{self.stage_rel_dir}/done.json",
                commit_message=f"done: {self.stage_rel_dir}",
            )
        return done_path
