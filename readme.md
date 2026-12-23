<h1 align="center">
  <img src="Assets/title.svg" alt="LiveST" width="720">
</h1>

<p align="center"><em>LiteST-K: Lightweight flow-free two-frame Space-Time Video Super-Resolution (STVSR)</em></p>

<p align="center">
  <img src="https://img.shields.io/github/license/CBG6682/LiveST?style=flat&logo=opensourceinitiative&logoColor=white&labelColor=454545&color=E91E63" alt="license">
  <img src="https://img.shields.io/github/last-commit/CBG6682/LiveST?style=flat&logo=git&logoColor=white&labelColor=454545&color=E91E63" alt="last commit">
  <img src="https://img.shields.io/github/languages/top/CBG6682/LiveST?style=flat&labelColor=454545&color=E91E63" alt="top language">
  <img src="https://img.shields.io/github/languages/count/CBG6682/LiveST?style=flat&labelColor=454545&color=E91E63" alt="languages">
</p>

<p align="center"><em>Built with the tools and technologies:</em></p>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/CUDA-76B900.svg?style=flat&logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/NumPy-013243.svg?style=flat&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E.svg?style=flat&logo=huggingface&logoColor=white" alt="Hugging Face">
  <img src="https://img.shields.io/badge/Pytest-0A9EDC.svg?style=flat&logo=pytest&logoColor=white" alt="Pytest">
</p>

<div align="center">

| **6.70M** | **41.96 FPS** | **51.4 MB** | **+1.04 dB** |
|:---:|:---:|:---:|:---:|
| Small (Track A) params | Vid4 inference speed | Peak inference VRAM | Over Bicubic+4x (Vid4) |

</div>

<details>
<summary><b>Table of Contents</b></summary>

- [Project summary](#project-summary)
- [Architecture](#architecture)
- [Results](#results)
- [Limitations](#limitations)
- [Quick start](#quick-start)
- [Future directions](#future-directions)
- [License](#license)

</details>

---

## Project summary

`LiveST` implements **LiteST-K**, a flow-free two-frame STVSR model that takes a low-resolution frame pair `(I_t, I_{t+1})` and jointly outputs three high-resolution frames `(SR_t, SR_mid, SR_{t+1})` at `t = 0.5`.

| Field | Details |
| :--- | :--- |
| **Task** | Two-frame STVSR (`×4` spatial / `×2` temporal in Track A; `×2` / `×2` in Track B) |
| **Input → output** | Track A: `180×320 → 720×1280` · Track B: `360×640 → 720×1280` |
| **Model configs** | `tiny` (~2.34M), `small` (**6.697M**, `Configs/base_track_a.yaml`), `base` (~11.55M) |
| **Trained weights** | Only **Track A Small (`track_a_small_v2`)** on Hugging Face (`CBG6682/LiveST`); `tiny`, `base`, and Track B are config-only |
| **HF checkpoint paths** | `checkpoints/track_a/small/track_a_small_v2/stage1/{best,last}/` (recommended: `stage1/best/ema.safetensors`, ~25.6 MB) and `stage2/{best,last}/` |
| **Training data** | Stage 1: `bijinc/vimeo-90k-medium` (`40k` steps, FP16) · Stage 2: `danjacobellis/vimeo1080p` (`3k` steps, FP16) |
| **Evaluation data** | `Vimeo-90K-T` (`paschalc24/vimeo-90k-test-full`, 3,782 samples) · `Vid4` (`Iceclear/REDS4/Vid4.zip`, 237 samples) |
| **CUDA submodules** | `Varlen-Attention`, `Varlen-Convolution`, `Varlen-Gated-DeltaNet`, `Vision-Gated-DeltaNet`, `cutlass` |
| **Cloud workflows** | `probe.ipynb` (quick check & preprocessing) · `demo.ipynb` (full Stage 1/2 train, eval & benchmark) |

---

## Architecture

`LiteST-K` avoids optical flow by packing variable-length inputs onto a `4×4` patch grid (`48` channels) and aligning both tracks onto a shared `45×80` trunk grid. A single weight-shared decoder processes all `3B` frames (`t`, `mid`, `t+1`) in one packed pass using bidirectional DeltaNet mixing instead of high-resolution self-attention.

```mermaid
flowchart LR
    IN["LR pair (2B)"] --> PACK["Patchify p=4"]
    IN --> BIC["Bicubic base"]
    PACK --> STEM["PatchEmbed + StemRefine"]
    STEM --> ENTRY["TrackEntry"]
    ENTRY --> TRUNK["VarlenTrunk"]
    TRUNK --> INTERP["Temporal Interpolator"]
    STEM --> GATE["Gated Skip"]
    TRUNK --> DEC["Shared Decoder"]
    INTERP --> DEC
    GATE --> DEC
    DEC --> BLEND["Gated Bicubic + Residual"]
    BIC --> BLEND
    BLEND --> OUT["SR (t, mid, t+1)"]
```

| Module | Design | Role |
| :--- | :--- | :--- |
| **Stem & TrackEntry** | `PatchEmbed(48 → 64, k=3)` + residual `VarlenConv2d` + `TrackEntry` (`s=1` / `s=2`) | Maps Track A/B onto the shared `45×80` trunk grid. |
| **VarlenTrunk** | `6` blocks: `VarlenPEG`, `VarlenRMSNorm`, Fused 2D RoPE GQA, `SwiGLUMLP`; odd blocks add Pair Self-Attention with `frame_emb` | Exchanges spatial and cross-frame context between `(I_t, I_{t+1})`. |
| **Temporal Interpolator** | `q_fuse` + `q_peg`, `kv_stride=1`, `3` Cross-Attn blocks + `SwiGLUMLP` | Builds midpoint features `F_mid` without `kv_stride` downsampling. |
| **Gated Skip** | Zero-init `Linear(3*C0, 2*C0)` + `sigmoid` conditioned on `|s_{t+1} - s_t|` | Motion-aware skip blending for the midpoint frame. |
| **Shared Decoder** | `UpConv3 + PS(×2)` + `SkipFuse` + `2× gdn_bidir` (`HORIZ`/`VERT`) + refine + `UpConv5 + PS(×2)` | Jointly decodes all `3B` frames faster than high-res self-attention. |
| **Gated Midpoint Bicubic** | Zero-init `mid_bic_conv` + `mid_bic_ps` + FP32 `sigmoid` | Per-pixel blend of `bic_t` and `bic_t1` plus predicted residual. |
| **AuxLRHead** *(train only)* | Auxiliary LR midpoint supervision (`w_aux_lr=0.15`) | Guides interpolator training with `0` inference cost. |

- **Loss composition (FP32):** `VarlenCharbonnierLoss` (`w_t=1.0`, `w_t1=1.0`, `w_mid=2.0`), `VarlenMultiScaleEdgeLoss` (`w_edge=0.05`), `VarlenFFTLoss` (`w_fft=0.02`), `loss_aux_lr` (`0.15`), and Stage 2 `VarlenTemporalConsistencyLoss` (`w_temp=0.05`).
- **Key trade-off:** Zero-init gates (`mid_skip_gate`, `mid_bic_conv`) keep optimization stable at step 0, while limiting context to two frames trades away multi-frame occlusion reasoning for low VRAM (`51.4 MB` peak inference) and real-time throughput (`41.96 FPS`).

---

## Results

Measured for **`LiteST-K-Small-A` (`track_a_small_v2`)** on GPU with Y-channel `PSNR`/`SSIM` (`crop_border=4`). Arrows indicate direction (`↑` higher is better, `↓` lower is better); bold values mark the best result per dataset (and lowest runtime/VRAM on `Vid4`).

- **Training stats:** Stage 1 (`40,000` steps) ran at `0.703 s/step`, `1329.4 MB` VRAM (`56` GradScaler skips = `0.14%`). Stage 2 (`3,000` steps) ran at `1.013 s/step`, `1382.2 MB` VRAM (`0` skips).

| Dataset | Checkpoint | `PSNR_center` (dB) ↑ | `SSIM_center` ↑ | `PSNR_end` (dB) ↑ | `SSIM_end` ↑ | `LPIPS` ↓ | `tOF` ↓ | Latency med / p95 (ms) ↓ | VRAM (MB) ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Vimeo-T** (3,782) | Stage 1 (`@40k`) | **30.554** | **0.8615** | **32.137** | **0.8815** | **0.2344** | **0.6366** | — | — |
| **Vimeo-T** (3,782) | Stage 2 (`best@500`) | 30.544 | 0.8611 | 32.134 | 0.8814 | 0.2369 | 0.6479 | — | — |
| **Vid4** (237) | Stage 1 (`@40k`) | 23.898 | **0.6519** | 24.136 | **0.6538** | **0.4589** | 0.2568 | — | — |
| **Vid4** (237) | Stage 2 (`best@500`) | **23.899** | 0.6514 | 24.136 | 0.6535 | 0.4610 | **0.2564** | 23.83 / 24.84 | 51.4 |
| **Vid4** (237) | Bicubic+4x | 22.863 | 0.5665 | 23.296 | 0.5851 | 0.5986 | 0.3032 | **1.10 / 1.19** | **20.9** |

> [!TIP]
> **`stage1/best`** (`@40k`) matches or slightly beats `stage2/best` (`@500`) across all Vimeo-T metrics and Vid4 `SSIM`/`LPIPS`. Use `stage1/best/ema.safetensors` as the default checkpoint.

<p align="center">
  <img src="Assets/track_a_small_v2/train_track_a_small_v2_stage1.png" alt="Stage 1 loss and validation PSNR curves" width="85%">
</p>

<p align="center">
  <img src="Assets/track_a_small_v2/train_track_a_small_v2_stage2.png" alt="Stage 2 loss and validation PSNR curves" width="85%">
</p>

<p align="center">
  <img src="Assets/track_a_small_v2/eval_stage1_vid4_cases.png" alt="Stage 1 visual comparison on Vid4" width="85%">
</p>

<p align="center">
  <img src="Assets/track_a_small_v2/eval_stage1_vimeo_t_cases.png" alt="Stage 1 visual comparison on Vimeo-T" width="85%">
</p>

<p align="center">
  <img src="Assets/track_a_small_v2/infer/sr_mid_t0.50.png" alt="Sample interpolated SR frame at t=0.50" width="45%">
</p>

---

## Limitations

- **Gap vs multi-frame STVSR papers:** `LiteST-K-Small-A` (`23.90 dB` center / `24.14 dB` endpoints on `Vid4`, `SSIM 0.652`) trails multi-frame baselines such as `Zooming Slow-Mo`, `TMNet`, and `RSTT-S/L` (`~26.1–26.5 dB`, `SSIM ~0.796–0.805`) by about **`2.0–2.6 dB`**, and trails published `Vimeo-T` splits (`33.1–37.0 dB`).
- **Two-frame context limit:** Only `(I_t, I_{t+1})` are visible, preventing longer temporal reasoning across occlusions and large motion.
- **Stage 1 plateau and short budget:** Validation gain flattened to `+0.003 dB` over `38k → 40k` (`30.344 → 30.347 dB`); `40k` steps on `vimeo-90k-medium` triplets is far shorter than `200k–600k` iterations on full septuplets.
- **Stage 2 domain drift:** Finetuning on sharper `vimeo1080p` (`PSNR_end ≈ 38.65 dB` vs `31.69 dB` on Vimeo90k) at `lr_stage2 = 2e-5` (`20×` Stage 1's final LR `1e-6`) raises `grad_norm` (`0.039 → 0.14–0.51`) and lowers `ExtraVal` from `30.347` to `30.270 dB`.
- **Protocol differences:** Papers commonly average all frames (endpoints score `+1.58 dB` higher than `center` on Vimeo-T here) and may use slightly different LR bicubic downscaling conventions.
- **Incomplete matrix of weights and runtime runs:** Only `track_a_small_v2` has trained checkpoints (`tiny`, `base`, and `Track B` are config-only), and `Vid4` latency/VRAM were measured on Stage 2 (`best@500`) rather than directly on the recommended `stage1/best` checkpoint.

---

## Quick start

Requires Python `>= 3.10`, a CUDA GPU, and PyTorch `>= 2.0.0`. Clone with `--recursive` to pull the `Third_party/` kernel submodules.

```bash
git clone --recursive https://github.com/CBG6682/LiveST.git
cd LiveST
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

### Inference (auto-downloads `stage1/best` from Hugging Face)

```bash
python Scripts/infer.py \
  --config Configs/base_track_a.yaml \
  --ckpt Checkpoints/track_a/small/track_a_small_v2/stage1/best \
  --hf-ckpt-rel checkpoints/track_a/small/track_a_small_v2/stage1/best \
  --use-ema \
  --frame0 Assets/track_a_small_v2/infer_inputs/frame0.png \
  --frame1 Assets/track_a_small_v2/infer_inputs/frame1.png \
  --t 0.5 \
  --out-dir Assets/infer_out
```

### Evaluation and training

```bash
# Evaluate on preprocessed Vid4 shards
python Scripts/eval.py \
  --config Configs/base_track_a.yaml \
  --ckpt Checkpoints/track_a/small/track_a_small_v2/stage1/best \
  --hf-ckpt-rel checkpoints/track_a/small/track_a_small_v2/stage1/best \
  --use-ema --data-dir data/vid4 --visualize

# Train Stage 1 (pretrain) and Stage 2 (warm-start from stage1/best)
python Scripts/train.py --config Configs/base_track_a.yaml --stage 1 --data-dir data/vimeo_medium --val-dir data/vimeo_medium
python Scripts/train.py --config Configs/base_track_a.yaml --stage 2 --no-resume --data-dir data/vimeo1080p --val-dir data/vimeo1080p --extra-val-dir data/vimeo_medium
```

For full cloud runs (Kaggle), use `probe.ipynb` for preprocessing/sanity checks and `demo.ipynb` for Stage 1, Stage 2, evaluation, and benchmarking.

---

## Future directions

Each next step below directly addresses a limitation documented above:

- **Stabilize Stage 2 finetuning:** Reduce `lr_stage2` closer to Stage 1's final LR, mix `vimeo-90k` replay data with `vimeo1080p` to curb domain drift, and ablate `w_temp` so endpoint and `LPIPS` metrics do not regress.
- **Scale training data and schedule:** Move beyond the short triplet-only Stage 1 budget (`40k` steps on `vimeo-90k-medium`) toward longer schedules on full septuplet sequences to test where validation actually saturates.
- **Broaden temporal context:** Investigate multi-frame conditioning or recurrent state reuse beyond the current `(I_t, I_{t+1})` pair to better handle occlusions and large motion while retaining the flow-free varlen pipeline.
- **Complete the model and track suite:** Train and evaluate the existing `tiny`, `base`, and `Track B` (`2×` / `2×`) YAML configs, and run direct latency/VRAM benchmarking on `stage1/best`.
- **Standardize evaluation and arbitrary-`t` inference:** Report both `center` and all-frame averages under unified downscaling settings (see `Docs/protocol.md`), and validate the optional `enable_t_embed` path for non-midpoint interpolation.

---

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
