"""FP16-safe STVSR training engine with cosine+warmup schedule, EMA, and HF sync."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from LiveST.Data.collator import VarlenGPUPrefetcher
from LiveST.Engine.checkpoint import CheckpointManager, ModelEMA
from LiveST.Engine.evaluator import STVSREvaluator
from LiveST.Modules.losses import LiteSTKLoss
from LiveST.Utils.config import ExperimentConfig


def _build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    lr_max: float,
    lr_min: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a linear-warmup + cosine-decay LR scheduler."""
    min_ratio = float(lr_min) / max(float(lr_max), 1e-12)
    warm = max(0, int(warmup_steps))
    total = max(1, int(total_steps))

    def lr_lambda(step: int) -> float:
        if warm > 0 and step < warm:
            return float(step + 1) / float(warm)
        if step >= total:
            return min_ratio
        progress = float(step - warm) / float(max(1, total - warm))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class STVSRTrainer:
    """Manage Stage 1 / Stage 2 training of LiteST-K with checkpointing and time budgets."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        model: nn.Module,
        ckpt_manager: CheckpointManager,
        stage: int = 1,
        device: torch.device | str | None = None,
        evaluator: STVSREvaluator | None = None,
    ) -> None:
        if stage not in (1, 2):
            raise ValueError(f"stage must be 1 or 2, got {stage}.")
        self.cfg = cfg
        self.stage = int(stage)
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.use_cuda = self.device.type == "cuda"
        self.model = model.to(self.device)
        self.ckpt = ckpt_manager
        self.evaluator = evaluator

        tcfg = cfg.train
        self.total_steps = int(tcfg.stage1_steps if self.stage == 1 else tcfg.stage2_steps)
        lr_max = float(tcfg.lr_stage1 if self.stage == 1 else tcfg.lr_stage2)

        self.criterion = LiteSTKLoss(tcfg).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr_max,
            betas=tuple(tcfg.adam_betas),
            weight_decay=float(tcfg.weight_decay),
        )
        warmup_steps = int(tcfg.warmup_steps if self.stage == 1 else tcfg.warmup_steps_stage2)
        self.scheduler = _build_cosine_warmup_scheduler(
            self.optimizer,
            total_steps=self.total_steps,
            warmup_steps=warmup_steps,
            lr_max=lr_max,
            lr_min=tcfg.lr_min,
        )
        init_scale = float(
            tcfg.scaler_init_scale_stage1 if self.stage == 1 else tcfg.scaler_init_scale_stage2
        )
        self.scaler = torch.amp.GradScaler(
            "cuda",
            init_scale=init_scale,
            growth_interval=int(tcfg.scaler_growth_interval),
            enabled=self.use_cuda,
        )
        self.ema = ModelEMA(self.model, decay=tcfg.ema_decay)

        self.step = 0
        self.epoch = 0
        self.best_metric = -float("inf")
        self.history: list[dict[str, float]] = []

    def _maybe_resume(
        self,
        sampler: Any | None = None,
        prev_stage_rel_dir: str | None = None,
        prev_stage_local_dir: str | Path | None = None,
    ) -> bool:
        """Resume from current stage checkpoint or warm-start from previous stage best."""
        if not self.cfg.train.resume:
            self.ckpt.clear_local_stage()
            self.step = 0
            self.epoch = 0
            self.best_metric = -float("inf")
            self.history = []
            # Warm-start Stage 2 weights from Stage 1 best without restoring optimizer or counters.
            if self.stage == 2 and (prev_stage_rel_dir or prev_stage_local_dir):
                prev_state = self.ckpt.load(
                    model=self.model,
                    ema=self.ema,
                    slot="best",
                    resume=True,
                    restore_optimizer=False,
                    restore_rng=False,
                    prev_stage_rel_dir=prev_stage_rel_dir,
                    prev_stage_local_dir=prev_stage_local_dir,
                    warm_start_only=True,
                )
                return bool(prev_state["loaded"])
            return False

        state = self.ckpt.load(
            model=self.model,
            ema=self.ema,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            slot="last",
            resume=True,
            restore_optimizer=True,
            restore_rng=True,
        )
        if state["loaded"]:
            self.step = state["step"]
            self.epoch = state["epoch"]
            self.best_metric = state["best_metric"]
            if state.get("history") is not None:
                self.history = list(state["history"])
            if sampler is not None and state["sampler"] is not None:
                sampler.load_state_dict(state["sampler"])
            return True

        # Stage 2 warm-start from Stage 1 best weights if available.
        if prev_stage_rel_dir or prev_stage_local_dir:
            prev_state = self.ckpt.load(
                model=self.model,
                ema=self.ema,
                slot="best",
                resume=True,
                restore_optimizer=False,
                restore_rng=False,
                prev_stage_rel_dir=prev_stage_rel_dir,
                prev_stage_local_dir=prev_stage_local_dir,
                warm_start_only=True,
            )
            if prev_state["loaded"]:
                return True
        return False

    def _save_checkpoint(
        self,
        slot: str,
        sampler: Any | None,
        sync_hf: bool,
        resume_flag: bool,
        fatal_hf: bool = False,
    ) -> None:
        """Save checkpoint locally first, then optionally sync to HuggingFace Hub safely."""
        slot_dir = self.ckpt.save(
            slot=slot,
            model=self.model,
            ema=self.ema,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            step=self.step,
            epoch=self.epoch,
            best_metric=self.best_metric,
            sampler_state=sampler.state_dict() if sampler is not None else None,
            history=self.history,
            sync_hf=False,
            resume_flag=resume_flag,
        )
        if sync_hf and self.ckpt.hf is not None and self.ckpt.hf.enabled and self.ckpt.stage_rel_dir:
            try:
                self.ckpt.hf.upload_checkpoint(
                    local_dir=slot_dir,
                    stage_rel_dir=self.ckpt.stage_rel_dir,
                    slot=slot,
                    resume=resume_flag,
                )
            except Exception as exc:
                if fatal_hf:
                    raise
                print(
                    f"[warn] HF checkpoint upload failed for slot '{slot}' at step {self.step}: "
                    f"{exc}. Local checkpoint is preserved at {slot_dir}."
                )

    def _resolve_val_every_steps(self) -> int:
        """Resolve effective validation interval for the active training stage."""
        tcfg = self.cfg.train
        v1 = int(tcfg.val_every_steps)
        if self.stage == 1:
            return v1
        v2 = int(getattr(tcfg, "val_every_steps_stage2", 0))
        if v1 > 0 and v2 > 0:
            return min(v1, v2)
        if v1 > 0:
            return v1
        if v2 > 0:
            return v2
        return 0

    def _run_validation(
        self,
        val_dataset: Any,
        extra_val_dataset: Any | None,
        max_val_samples: int | None,
        sampler: Any | None,
        first_fresh_save: bool,
    ) -> bool:
        """Evaluate EMA weights on validation sets and update the best checkpoint."""
        if self.evaluator is None:
            return first_fresh_save
        eval_res = self.evaluator.evaluate(
            self.ema.module,
            val_dataset,
            max_samples=max_val_samples,
            compute_tof=False,
        )
        val_psnr = float(eval_res["psnr_center"])
        if self.history and self.history[-1]["step"] == float(self.step):
            self.history[-1]["val_psnr"] = val_psnr
        else:
            self.history.append({"step": float(self.step), "val_psnr": val_psnr})

        print(
            f"[Stage {self.stage} | Val @ {self.step:06d}] "
            f"PSNR={val_psnr:.3f} dB SSIM={eval_res['ssim_center']:.4f} "
            f"PSNR_end={eval_res['psnr_endpoints']:.3f} dB"
        )
        extra_val_psnr: float | None = None
        if extra_val_dataset is not None:
            extra_res = self.evaluator.evaluate(
                self.ema.module,
                extra_val_dataset,
                max_samples=max_val_samples,
                compute_tof=False,
            )
            extra_val_psnr = float(extra_res["psnr_center"])
            self.history[-1]["extra_val_psnr"] = extra_val_psnr
            print(
                f"[Stage {self.stage} | ExtraVal @ {self.step:06d}] "
                f"PSNR={extra_val_psnr:.3f} dB SSIM={extra_res['ssim_center']:.4f} "
                f"PSNR_end={extra_res['psnr_endpoints']:.3f} dB"
            )
        selection_metric = (
            0.5 * (val_psnr + extra_val_psnr)
            if (self.stage == 2 and extra_val_psnr is not None)
            else val_psnr
        )
        if selection_metric > self.best_metric:
            self.best_metric = selection_metric
            self._save_checkpoint(
                slot="best",
                sampler=sampler,
                sync_hf=True,
                resume_flag=not first_fresh_save,
                fatal_hf=False,
            )
            first_fresh_save = False
        return first_fresh_save

    def fit(
        self,
        train_loader: Any,
        val_dataset: Any | None = None,
        max_steps: int | None = None,
        max_val_samples: int | None = None,
        prev_stage_rel_dir: str | None = None,
        sampler: Any | None = None,
        prev_stage_local_dir: str | Path | None = None,
        extra_val_dataset: Any | None = None,
    ) -> dict[str, Any]:
        """Run training loop up to `total_steps` or `budget_hours` with periodic HF sync."""
        target_steps = self.total_steps if max_steps is None else min(self.total_steps, int(max_steps))
        tcfg = self.cfg.train
        grad_accum = max(1, int(tcfg.grad_accum_steps))
        val_every = self._resolve_val_every_steps()
        last_val_step = -1
        sync_interval_s = max(0.0, float(tcfg.hf_sync_every_minutes) * 60.0)
        budget_s = float(tcfg.budget_hours) * 3600.0 if tcfg.budget_hours > 0 else float("inf")

        self._maybe_resume(
            sampler=sampler,
            prev_stage_rel_dir=prev_stage_rel_dir,
            prev_stage_local_dir=prev_stage_local_dir,
        )
        self.model.train()

        start_time = time.monotonic()
        last_hf_sync = start_time
        stopped_by_budget = False
        first_fresh_save = not tcfg.resume

        self.optimizer.zero_grad(set_to_none=True)
        micro_step = 0
        running_logs: dict[str, float] = {}
        window_logs: dict[str, float] = {}
        window_steps = 0
        steps_this_run = 0
        skipped_steps = 0
        last_grad_norm = 0.0
        window_grad_norm = 0.0
        window_grad_steps = 0

        if self.use_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

        while self.step < target_steps:
            if sampler is not None and hasattr(sampler, "set_epoch"):
                sampler.set_epoch(self.epoch)

            prefetcher = VarlenGPUPrefetcher(
                train_loader,
                device=self.device,
                pin_memory=self.cfg.data.pin_memory,
            )

            for batch in prefetcher:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_cuda):
                    outputs = self.model(batch)
                    loss, logs = self.criterion(outputs, batch, stage=self.stage)
                    scaled_loss = loss / float(grad_accum)

                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite loss encountered at step {self.step}: {logs}"
                    )

                self.scaler.scale(scaled_loss).backward()
                micro_step += 1

                for k, v in logs.items():
                    running_logs[k] = running_logs.get(k, 0.0) + v / float(grad_accum)

                if micro_step % grad_accum != 0:
                    continue

                if tcfg.grad_clip > 0.0:
                    self.scaler.unscale_(self.optimizer)
                    norm_t = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=float(tcfg.grad_clip)
                    )
                    if torch.isfinite(norm_t):
                        last_grad_norm = float(norm_t.item())
                        window_grad_norm += last_grad_norm
                        window_grad_steps += 1

                scale_before = self.scaler.get_scale() if self.use_cuda else 1.0
                self.scaler.step(self.optimizer)
                self.scaler.update()
                cur_scale = float(self.scaler.get_scale()) if self.use_cuda else 1.0
                step_skipped = self.use_cuda and (cur_scale < scale_before)
                if self.use_cuda:
                    min_scale = float(tcfg.scaler_min_scale)
                    if cur_scale < min_scale:
                        reset_scale = max(16.0, min_scale)
                        self.scaler.update(new_scale=reset_scale)
                        print(
                            f"[warn] GradScaler scale ({cur_scale:.2g}) dropped below "
                            f"scaler_min_scale ({min_scale:.2g}) at step {self.step}; "
                            f"resetting to {reset_scale:.2g}."
                        )
                self.optimizer.zero_grad(set_to_none=True)
                if step_skipped:
                    skipped_steps += 1
                else:
                    self.scheduler.step()
                    self.ema.update(self.model)

                self.step += 1
                steps_this_run += 1
                lr_now = float(self.optimizer.param_groups[0]["lr"])
                for k, v in running_logs.items():
                    window_logs[k] = window_logs.get(k, 0.0) + v
                window_steps += 1
                running_logs = {}

                if self.step % max(1, tcfg.log_every_steps) == 0 or self.step == 1 or self.step == target_steps:
                    denom = float(max(1, window_steps))
                    avg_logs = {k: v / denom for k, v in window_logs.items()}
                    avg_grad_norm = (
                        window_grad_norm / float(window_grad_steps)
                        if window_grad_steps > 0
                        else last_grad_norm
                    )
                    grad_scale = float(self.scaler.get_scale()) if self.use_cuda else 1.0
                    step_log = {
                        "step": float(self.step),
                        "lr": lr_now,
                        "grad_norm": avg_grad_norm,
                        "grad_scale": grad_scale,
                        "skipped_steps": float(skipped_steps),
                        **avg_logs,
                    }
                    self.history.append(step_log)
                    window_logs = {}
                    window_steps = 0
                    window_grad_norm = 0.0
                    window_grad_steps = 0
                    print(
                        f"[Stage {self.stage} | Step {self.step:06d}/{target_steps:06d}] "
                        f"loss={step_log.get('loss_total', 0.0):.5f} "
                        f"t={step_log.get('loss_t', 0.0):.4f} "
                        f"mid={step_log.get('loss_mid', 0.0):.4f} "
                        f"aux={step_log.get('loss_aux_lr', 0.0):.4f} "
                        f"enc={step_log.get('loss_aux_enc', 0.0):.4f} "
                        f"edge={step_log.get('loss_edge', 0.0):.4f} "
                        f"fft={step_log.get('loss_fft', 0.0):.4f} "
                        f"gnorm={avg_grad_norm:.3f} scale={grad_scale:.2g} "
                        f"skip={skipped_steps} lr={lr_now:.2e}"
                    )

                if (
                    self.evaluator is not None
                    and val_dataset is not None
                    and val_every > 0
                    and (self.step % val_every == 0 or self.step == target_steps)
                ):
                    first_fresh_save = self._run_validation(
                        val_dataset=val_dataset,
                        extra_val_dataset=extra_val_dataset,
                        max_val_samples=max_val_samples,
                        sampler=sampler,
                        first_fresh_save=first_fresh_save,
                    )
                    last_val_step = self.step

                if tcfg.ckpt_every_steps > 0 and self.step % tcfg.ckpt_every_steps == 0:
                    now = time.monotonic()
                    do_sync = (now - last_hf_sync) >= sync_interval_s
                    self._save_checkpoint(
                        slot=f"step_{self.step:06d}",
                        sampler=sampler,
                        sync_hf=do_sync,
                        resume_flag=not first_fresh_save,
                        fatal_hf=False,
                    )
                    if do_sync:
                        last_hf_sync = now
                        first_fresh_save = False

                # Periodic wall-clock HF sync to preserve progress across session drops.
                now_sync = time.monotonic()
                if sync_interval_s > 0.0 and (now_sync - last_hf_sync) >= sync_interval_s:
                    self._save_checkpoint(
                        slot="last",
                        sampler=sampler,
                        sync_hf=True,
                        resume_flag=not first_fresh_save,
                        fatal_hf=False,
                    )
                    last_hf_sync = now_sync
                    first_fresh_save = False

                elapsed = time.monotonic() - start_time
                if elapsed >= budget_s:
                    stopped_by_budget = True
                    print(
                        f"[Stage {self.stage}] Time budget ({tcfg.budget_hours:.2f}h) reached "
                        f"at step {self.step}. Saving last checkpoint and exiting cleanly."
                    )
                    break

                if self.step >= target_steps:
                    break

            if stopped_by_budget or self.step >= target_steps:
                break
            self.epoch += 1
            if sampler is not None and hasattr(sampler, "set_epoch"):
                sampler.set_epoch(self.epoch, reset_cursor=True)

        # Validate once before exit when stopped early by time budget so `best/` exists.
        if (
            stopped_by_budget
            and self.evaluator is not None
            and val_dataset is not None
            and val_every > 0
            and steps_this_run > 0
            and last_val_step != self.step
        ):
            first_fresh_save = self._run_validation(
                val_dataset=val_dataset,
                extra_val_dataset=extra_val_dataset,
                max_val_samples=max_val_samples,
                sampler=sampler,
                first_fresh_save=first_fresh_save,
            )

        # Always save final `last/` checkpoint and sync to HF if enabled.
        self._save_checkpoint(
            slot="last",
            sampler=sampler,
            sync_hf=True,
            resume_flag=not first_fresh_save,
            fatal_hf=False,
        )

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0))
            if self.use_cuda
            else 0.0
        )
        completed = self.step >= self.total_steps and not stopped_by_budget
        summary = {
            "stage": self.stage,
            "step": self.step,
            "epoch": self.epoch,
            "best_metric": self.best_metric if math.isfinite(self.best_metric) else None,
            "completed": completed,
            "stopped_by_budget": stopped_by_budget,
            "peak_vram_mb": peak_vram_mb,
            "sec_per_step": (
                float((time.monotonic() - start_time) / float(steps_this_run))
                if steps_this_run > 0
                else 0.0
            ),
            "skipped_steps": int(skipped_steps),
            "history": self.history,
        }
        if completed:
            done_path = self.ckpt.mark_stage_done(summary, sync_hf=False)
            if self.ckpt.hf is not None and self.ckpt.hf.enabled and self.ckpt.stage_rel_dir:
                try:
                    self.ckpt.hf.upload_file(
                        done_path,
                        f"{self.ckpt.stage_rel_dir}/done.json",
                        commit_message=f"done: {self.ckpt.stage_rel_dir}",
                    )
                except Exception as exc:
                    print(
                        f"[warn] HF done.json upload failed for {self.ckpt.stage_rel_dir}: {exc}. "
                        "Local done.json was saved."
                    )
        return summary
