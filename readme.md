<h1 align="center">
  <img src="Assets/title.svg" alt="LiveST" width="720">
</h1>

<p align="center"><em>LiteST-K: Lightweight Flow-Free Two-Frame Space-Time Video Super-Resolution (STVSR)</em></p>

<p align="center">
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
| Track A Small parameters | Inference speed on Vid4 | Peak inference VRAM | Gain over Bicubic+4x (Vid4) |

</div>

<details>
<summary><b>Table of Contents</b></summary>

- [Overview and models](#overview-and-models)
- [Architecture](#architecture)
- [Performance and visual results](#performance-and-visual-results)
- [Limitations and weakness analysis](#limitations-and-weakness-analysis)
- [Installation and usage](#installation-and-usage)
- [Project structure](#project-structure)
- [License](#license)

</details>

---

## Overview and models

`LiveST` implements **LiteST-K** for two-frame **Space-Time Video Super-Resolution (STVSR)**. Given a pair of low-resolution frames `(I_t, I_{t+1})`, the model jointly reconstructs three high-resolution frames `(SR_t, SR_mid, SR_{t+1})` at `t = 0.5` without optical flow estimation.

- **Flow-free design:** Spatio-temporal alignment is handled directly by varlen attention and gated interpolation layers on GPU.
- **Two scaling tracks:** Supports **Track A** (`×4` spatial, `×2` temporal: `180×320 → 720×1280`) and **Track B** (`×2` spatial, `×2` temporal: `360×640 → 720×1280`).
- **Lightweight and low VRAM:** The default `LiteST-K-Small-A` (`Configs/base_track_a.yaml`) has `6.697M` parameters, runs at `23.83 ms/frame` (`41.96 FPS`), and uses `51.4 MB` peak VRAM during Vid4 inference.

| Model size | `c0` | `c_t` | `l_trunk` | `l_interp` | `H_q / H_kv` | Parameters (Track A) |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| `tiny` | 64 | 128 | 4 | 2 | 2 / 2 | ~2.34M |
| `small` *(default)* | 64 | 192 | 6 | 3 | 3 / 3 | **6.697M** |
| `base` | 64 | 256 | 8 | 3 | 4 / 4 | ~11.55M |

---

## Architecture

`LiteST-K` packs variable-length inputs onto a `4×4` patch grid (`48` channels) and decodes all three output frames in a single weight-shared decoder pass.

```mermaid
flowchart LR
    IN["LR pair (2B)"] --> PACK["Patchify p=4"]
    IN --> BIC["Bicubic base"]
    PACK --> STEM["PatchEmbed + StemRefine"]
    STEM --> ENTRY["TrackEntry"]
    ENTRY --> TRUNK["VarlenTrunk (Pair Attn + SwiGLU)"]
    TRUNK --> INTERP["Temporal Interpolator"]
    STEM --> GATE["Gated Skip"]
    TRUNK --> DEC["Shared Decoder (2x gdn_bidir)"]
    INTERP --> DEC
    GATE --> DEC
    DEC --> BLEND["Gated Bicubic + Residual"]
    BIC --> BLEND
    BLEND --> OUT["SR (t, mid, t+1)"]
```

| Module | Core components | Role |
| :--- | :--- | :--- |
| **Stem & TrackEntry** | `PatchEmbed(48 → 64, k=3)` + residual `VarlenConv2d` + `TrackEntry` (`s=1` / `s=2`) | Extracts low-resolution features and maps Track A/B onto the shared `45×80` trunk grid. |
| **VarlenTrunk** | `6` blocks with `VarlenPEG`, `VarlenRMSNorm`, Fused 2D RoPE GQA, `SwiGLUMLP`; odd blocks enable Joint Pair Self-Attention with `frame_emb` | Learns spatial representations and exchanges information directly across `(I_t, I_{t+1})`. |
| **VarlenTemporalInterpolator** | `q_fuse` + `q_peg`, `kv_stride=1`, `3` blocks of Fused 2D RoPE Cross-Attn + `SwiGLUMLP` | Synthesizes midpoint features `F_mid` without `kv_stride` downsampling to preserve motion cues. |
| **Motion-Aware Gated Skip** | `mid_skip_gate` (`Linear(3*C0, 2*C0)` zero-init, `sigmoid`) | Blends skip features from `I_t` and `I_{t+1}` conditioned on motion magnitude `|s_{t+1} - s_t|`. |
| **VarlenSharedDecoder** | `UpConv3 + PixelShuffle(×2)` + `SkipFuse` + `2× gdn_bidir` (`HORIZ`/`VERT`) + residual refine + `UpConv5 + PixelShuffle(×2)` | Reconstructs all `3B` frames jointly at lower cost than high-resolution self-attention. |
| **Gated Midpoint Bicubic** | Zero-init `mid_bic_conv` + `mid_bic_ps` + FP32 `sigmoid` | Mixes `bic_t` and `bic_t1` per pixel for the midpoint frame before adding the predicted residual. |
| **AuxLRHead** *(training only)* | `VarlenRMSNorm` + auxiliary LR midpoint prediction | Supervises the interpolator during training with `0` inference overhead. |

Training runs in two stages using an FP32 composite loss combining `VarlenCharbonnierLoss`, `VarlenMultiScaleEdgeLoss` (`w_edge=0.05`), `VarlenFFTLoss` (`w_fft=0.02`), `loss_aux_lr` (`w_aux_lr=0.15`), and `VarlenTemporalConsistencyLoss` (`w_temp=0.05`, Stage 2 only).

---

## Performance and visual results

Results for **`LiteST-K-Small-A` (`track_a_small_v2`)** after `40,000` Stage 1 steps (`bijinc/vimeo-90k-medium`, `0.703 s/step`, `1329.4 MB` VRAM, `56` GradScaler skips = `0.14%`) and `3,000` Stage 2 steps (`danjacobellis/vimeo1080p`, `1.013 s/step`, `1382.2 MB` VRAM, `0` skips).

### Stage 1 vs Stage 2 evaluation

*(Lower is better for `LPIPS` and `tOF`; `PSNR`/`SSIM` are evaluated on the Y channel with `crop_border=4`.)*

| Dataset | Checkpoint | `PSNR_center` (dB) ↑ | `SSIM_center` ↑ | `PSNR_end` (dB) ↑ | `SSIM_end` ↑ | `LPIPS` ↓ | `tOF` ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Vimeo-T** (3,782 samples) | Stage 1 (`@40k`) | **30.554** | **0.8615** | **32.137** | **0.8815** | **0.2344** | **0.6366** |
| **Vimeo-T** (3,782 samples) | Stage 2 (`best@500`) | 30.544 | 0.8611 | 32.134 | 0.8814 | 0.2369 | 0.6479 |
| **Vid4** (237 samples) | Stage 1 (`@40k`) | 23.898 | **0.6519** | 24.136 | **0.6538** | **0.4589** | 0.2568 |
| **Vid4** (237 samples) | Stage 2 (`best@500`) | **23.899** | 0.6514 | 24.136 | 0.6535 | 0.4610 | **0.2564** |

> [!TIP]
> For overall quality across **Vimeo-T** and **Vid4**, **`stage1/best`** (`@40k`) matches or slightly outperforms `stage2/best` (`@500`) and is recommended as the default inference checkpoint.

### Comparison against measured baseline (Vid4, 237 samples)

| Model | Params (M) | `PSNR_center` (dB) ↑ | `SSIM_center` ↑ | `LPIPS` ↓ | `tOF` ↓ | Latency median / p95 (ms) ↓ | FPS ↑ | Peak VRAM (MB) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LiteST-K-Small-A** *(Stage 2)* | 6.697 | **23.90** | **0.6514** | **0.4610** | **0.2564** | 23.83 / 24.84 | 41.96 | 51.4 |
| **Bicubic+4x** | 0.000 | 22.86 | 0.5665 | 0.5986 | 0.3032 | **1.10 / 1.19** | **906.78** | **20.9** |

### Training curves

Stage 1 converges monotonically through step `40,000` (`val PSNR = 30.347 dB`, `SSIM = 0.8435`). Stage 2 peaks early at steps `500–1,000` (`val PSNR = 30.900–30.902 dB` on `vimeo1080p`) and then drifts slightly downward on both `val` and `extra_val`.

<p align="center">
  <img src="Assets/track_a_small_v2/train_track_a_small_v2_stage1.png" alt="Stage 1 loss and validation PSNR curves" width="85%">
</p>

<p align="center">
  <img src="Assets/track_a_small_v2/train_track_a_small_v2_stage2.png" alt="Stage 2 loss and validation PSNR curves" width="85%">
</p>

### Visual outputs

Best and highest-error evaluation cases on `Vid4` and `Vimeo-T` (Stage 1):

<p align="center">
  <img src="Assets/track_a_small_v2/eval_stage1_vid4_cases.png" alt="Stage 1 visual comparison on Vid4" width="85%">
</p>

<p align="center">
  <img src="Assets/track_a_small_v2/eval_stage1_vimeo_t_cases.png" alt="Stage 1 visual comparison on Vimeo-T" width="85%">
</p>

Sample interpolated SR frame from an LR pair (`infer_inputs/frame0.png`, `frame1.png`):

<p align="center">
  <img src="Assets/track_a_small_v2/infer/sr_mid_t0.50.png" alt="Interpolated SR frame at t=0.50" width="50%">
</p>

---

## Limitations and weakness analysis

- **Gap vs multi-frame STVSR papers:** On `Vid4`, `LiteST-K-Small-A` (`23.90 dB` center / `24.14 dB` endpoints, `SSIM 0.652`) trails published multi-frame methods such as `Zooming Slow-Mo`, `TMNet`, and `RSTT-S/L` (typically `~26.1–26.5 dB`, `SSIM ~0.796–0.805`) by roughly **`2.0–2.6 dB`**. On `Vimeo-T`, `30.55 dB` center / `32.14 dB` endpoints is also below the `33.1–37.0 dB` range reported across Fast/Medium/Slow splits.
- **Two-frame context limit:** Processing only `(I_t, I_{t+1})` leaves the model without longer temporal context (4–7 frames or recurrent hidden state), limiting quality under large motion and occlusion.
- **Stage 1 plateau and short training budget:** On Stage 1 validation, steps `38k → 40k` only gained `+0.003 dB` (`30.344 → 30.347 dB`). Training for `40k` steps on the `vimeo-90k-medium` triplet subset is also much shorter than the `200k–600k` iterations on full septuplets used in prior papers.
- **Stage 2 domain drift:** Finetuning on `vimeo1080p` (`PSNR_end ≈ 38.65 dB` vs `31.69 dB` on Vimeo90k) with `lr_stage2 = 2e-5` (`20×` Stage 1's final LR of `1e-6`) raises `grad_norm` from `0.039` to `0.14–0.51` and causes `ExtraVal` to decline monotonically from `30.347 dB` to `30.270 dB`.
- **Metric and degradation differences:** Published numbers often average all output frames (including endpoints, which score `+1.58 dB` higher than `center` on Vimeo-T here) and may differ slightly in LR `bicubic` downscaling conventions.

> [!NOTE]
> Tuning Stage 2 alone (lower `lr_stage2`, mixing Vimeo90k samples, re-weighting `w_temp`) is expected mainly to prevent drift and yield modest gains (`~0.02–0.15 dB`). Closing the gap to multi-frame models requires expanding temporal context (multi-frame or recurrent state), verifying LR degradation parity, and increasing the training budget.

---

## Installation and usage

### Setup

Requires Python `>= 3.10` and a CUDA-capable GPU with PyTorch `>= 2.0.0`.

```bash
git clone https://github.com/CBG6682/LiveST.git
cd LiveST
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

### Training (`Scripts/train.py`)

```bash
# Stage 1: pretrain on preprocessed shards
python Scripts/train.py \
  --config Configs/base_track_a.yaml \
  --stage 1 \
  --data-dir data/vimeo_medium \
  --val-dir data/vimeo_medium \
  --ckpt-dir Checkpoints \
  --assets-dir Assets

# Stage 2: warm-start from stage1/best on vimeo1080p
python Scripts/train.py \
  --config Configs/base_track_a.yaml \
  --stage 2 \
  --no-resume \
  --data-dir data/vimeo1080p \
  --val-dir data/vimeo1080p \
  --extra-val-dir data/vimeo_medium \
  --ckpt-dir Checkpoints \
  --assets-dir Assets
```

### Evaluation and visualization (`Scripts/eval.py`)

```bash
python Scripts/eval.py \
  --config Configs/base_track_a.yaml \
  --ckpt Checkpoints/track_a/small/track_a_small_v2/stage1/best \
  --use-ema \
  --data-dir data/vid4 \
  --visualize \
  --out-json Assets/eval_vid4.json \
  --out-vis Assets/eval_vid4_cases.png
```

### Inference from an LR frame pair (`Scripts/infer.py`)

```bash
python Scripts/infer.py \
  --config Configs/base_track_a.yaml \
  --ckpt Checkpoints/track_a/small/track_a_small_v2/stage1/best \
  --use-ema \
  --frame0 Assets/track_a_small_v2/infer_inputs/frame0.png \
  --frame1 Assets/track_a_small_v2/infer_inputs/frame1.png \
  --t 0.5 \
  --out-dir Assets/infer_out
```

### Benchmark and notebooks

```bash
python Benchmark/bench_stvsr.py \
  --config Configs/base_track_a.yaml \
  --ckpt Checkpoints/track_a/small/track_a_small_v2/stage1/best \
  --data-dir data/vid4 \
  --out-dir Assets/bench
```

Two notebooks are also provided: `probe.ipynb` (quick verification and data preprocessing) and `demo.ipynb` (end-to-end Stage 1, Stage 2, evaluation, and benchmark pipeline for cloud environments such as Kaggle).

---

## Project structure

```text
LiveST/
├── Assets/                  # Loss curves, evaluation visualizations, and infer samples
├── Benchmark/               # Baseline, decoder mixer, codec, and STVSR Pareto benchmarks
├── Configs/                 # YAML configs for Track A/B, model sizes, and smoke tests
├── Docs/                    # Evaluation protocol and reference notes
├── LiveST/
│   ├── Data/                # Preprocessing, parquet dataset, and varlen token packing
│   ├── Engine/              # Checkpointing, trainer, and streaming evaluator
│   ├── Models/              # LiteST-K wrapper and factory
│   ├── Modules/             # Trunk, interpolator, decoder, norm/MLP, and losses
│   └── Utils/               # Config, environment, HF sync, metrics, and visualization
├── Scripts/                 # CLI tools for train, eval, infer, preprocess, and smoke test
├── Tests/                   # Unit and regression tests (pytest)
├── probe.ipynb              # Quick pre-run gate and preprocessing notebook
├── demo.ipynb               # Official training and evaluation notebook
├── pyproject.toml
└── requirements.txt
```

---

## License

No `LICENSE` file is currently included in this repository. Please contact the author before redistributing or using this code commercially.
