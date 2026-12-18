# STVSR Evaluation & Training Protocol Reference

This document consolidates the standard protocols used by published Space-Time Video Super-Resolution (STVSR) baselines for fair comparison against **LiteST-K** (Track A: ×4 spatial, ×2 temporal at Center `t = 0.5`; Track B: ×2 spatial, ×2 temporal).

---

## 1. Baseline Reference Summary

| Method | Category | Params (M) | Training Loss | LR / Optimizer | Training Data & Patch | Eval Metric & Channel | Crop Border |
|---|---|---:|---|---|---|---|---|
| **Zooming Slow-Mo** (CVPR 2020) | One-stage STVSR | ~11.1 | Charbonnier ($\varepsilon = 10^{-3}$) | Adam ($\beta = (0.9, 0.999)$), Cosine | Vimeo-90K-T septuplet, LR patch `32×32` (HR `128×128`) | PSNR / SSIM on **Y channel** (BT.601) | 4 px |
| **TMNet** (CVPR 2021) | One-stage continuous | ~12.3 | Charbonnier ($\varepsilon = 10^{-3}$) | Adam ($\beta = (0.9, 0.999)$), Cosine | Vimeo-90K-T septuplet, LR patch `64×64` (HR `256×256`) | PSNR / SSIM on **Y channel** (BT.601) | 4 px |
| **RSTT-S / RSTT-L** (CVPR 2022) | One-stage Transformer | ~4.7 / ~7.7 | Charbonnier ($\varepsilon = 10^{-3}$) | AdamW / Adam, Cosine | Vimeo-90K-T septuplet, LR patch `64×64` (HR `256×256`) | PSNR / SSIM on **Y channel** (BT.601) | 4 px |
| **SAFA** (ICCV 2023 / arXiv 2310.17294) | One-stage adaptive | ~4.94 | Charbonnier ($\varepsilon = 10^{-3}$) + scale-adaptive | Adam, Cosine | Vimeo-90K-T & Adobe240fps, HR patch `256×256` | PSNR / SSIM on **Y channel** (BT.601) | 4 px |
| **VideoINR** (CVPR 2022 / arXiv 2206.04647) | Continuous STVSR | ~11.3 | L1 / Charbonnier | Adam ($\beta = (0.9, 0.999)$), Cosine | Adobe240fps (100 train / 17 test), LR patch `32×32` | PSNR / SSIM on **Y channel** (BT.601) + RGB | 4 px |
| **MoTIF** (CVPR 2023) | Continuous STVSR | ~12.6 | L1 / Charbonnier | Adam, Cosine | Adobe240fps (100 train / 17 test), random scale & `t` | PSNR / SSIM on **Y channel** (BT.601) | 4 px |
| **BF-STVSR** (arXiv 2501.11043) | Continuous STVSR | ~13.5 | Charbonnier + temporal consistency | Adam, Cosine | Adobe240fps / Vimeo-90K-T | PSNR / SSIM on **Y channel** (BT.601) + LPIPS | 4 px |

> **Note:** Exact published PSNR/SSIM values must be verified against the original papers/official repos before quoting in `readme.md` or paper tables.

---

## 2. Standard Evaluation Datasets & Protocols

### 2.1 Vid4 (Track A: ×4 Spatial, ×2 Temporal)
- **Source:** `Iceclear/REDS4` (`Vid4.zip`, Apache-2.0, 4 sequences: `calendar`, `city`, `foliage`, `walk`).
- **Temporal sampling:** Subsample input frames by stride 2 (odd frames → input LR, even frames → middle GT at `t = 0.5`).
- **Boundary handling:** Skip first and last 2 boundary frames (`vid4_window_skip = 2`) where applicable, following Zooming Slow-Mo / TMNet / RSTT convention.
- **Metrics:** Y-channel PSNR/SSIM (ITU-R BT.601), `crop_border = 4`, full resolution, `batch_size = 1`.

### 2.2 Vimeo-90K-T (Track A: ×4 Spatial, ×2 Temporal)
- **Source:** `paschalc24/vimeo-90k-test-full` (3,782 triplets: `im1`, `im2`, `im3`, resolution `448×256`).
- **Inputs & Targets:** LR generated from `im1`, `im3` via bicubic downsampling with antialiasing; HR targets are `im1`, `im2` (`t = 0.5`), `im3`.
- **Metrics:** Y-channel PSNR/SSIM (ITU-R BT.601), `crop_border = 4`, plus optional RGB PSNR, LPIPS (AlexNet), and temporal warping error (`tOF`).

### 2.3 Color Space Conversion (ITU-R BT.601)
For an RGB image tensor in `[0, 1]`:
```text
Y = (16.0 + 65.481 * R + 128.553 * G + 24.966 * B) / 255.0
```
Wait for clamping to `[0, 1]` before computing PSNR (`20 * log10(1.0 / sqrt(MSE))`) and SSIM (Gaussian window `11×11`, `sigma = 1.5`).

---

## 3. Training Degradation & Loss Alignment

- **Downsampling (HR → LR):** `F.interpolate(..., mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)`.
- **Residual Skip (LR → HR):** `F.interpolate(..., mode="bicubic", align_corners=False, antialias=False)` for endpoints; midpoint residual is `(1 - t) * bic_t + t * bic_t1`.
- **Precision:** Model runs in **FP16** on Tesla T4 (`SM75`); `RMSNorm`, `Charbonnier`, `TemporalConsistency`, and evaluation metrics are computed strictly in **FP32**.
- **Loss Weights (fixed, no automatic balancer):**
  - Stage 1 (Vimeo-90K-medium pretraining): `w_t = 1.0`, `w_t1 = 1.0`, `w_mid = 1.0`, `w_aux_lr = 0.1`, `w_temp = 0.0`.
  - Stage 2 (Vimeo1080p finetuning): `w_t = 1.0`, `w_t1 = 1.0`, `w_mid = 1.0`, `w_aux_lr = 0.1`, `w_temp = 0.1` (plus one ablation run with `w_temp = 0.0`).
- **Crop Multiples:** LR crop dimensions must be divisible by `patch_size = 4`. HR crop dimensions must be divisible by `16` for Track A (×4) and `8` for Track B (×2).

---

## 4. Complexity Accounting Convention

- **MACs & FLOPs:** Reported per input frame pair `(I_t, I_{t+1})` at standard 720p target (`720×1280`):
  - Track A: LR `180×320` → HR `720×1280` (trunk grid `45×80`, 3,600 tokens).
  - Track B: LR `360×640` → HR `720×1280` (trunk grid `45×80`, 3,600 tokens).
- `FLOPs = 2 × MACs`.
- Custom CUDA ops (`VarlenConv2d`, `VarlenSelfAttention1D`, `VarlenCrossAttention1D`, `VisionDeltaBlock`) are profiled analytically in `Scripts/complexity.py` to avoid under-counting.
