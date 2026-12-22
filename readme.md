<h1 align="center">
  <img src="Assets/title.svg" alt="LiveST" width="720">
</h1>

<p align="center"><em>LiteST-K: Siêu phân giải không-thời gian video (STVSR) hai khung hình nhẹ, không dùng optical flow</em></p>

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
| Tham số Track A Small | Tốc độ infer trên Vid4 | Peak VRAM inference | So với Bicubic+4x (Vid4) |

</div>

<details>
<summary><b>Table of Contents</b></summary>

- [Giới thiệu và mô hình](#giới-thiệu-và-mô-hình)
- [Kiến trúc hệ thống](#kiến-trúc-hệ-thống)
- [Hiệu năng và kết quả trực quan](#hiệu-năng-và-kết-quả-trực-quan)
- [Phân tích điểm yếu](#phân-tích-điểm-yếu)
- [Cài đặt và sử dụng](#cài-đặt-và-sử-dụng)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Giấy phép](#giấy-phép)

</details>

---

## Giới thiệu và mô hình

`LiveST` cài đặt kiến trúc **LiteST-K** cho bài toán **Space-Time Video Super-Resolution (STVSR)** hai khung hình: nhận cặp khung hình độ phân giải thấp `(I_t, I_{t+1})` và tái tạo đồng thời 3 khung hình độ phân giải cao `(SR_t, SR_mid, SR_{t+1})` tại `t = 0.5` mà không cần ước lượng optical flow.

- **Không dùng optical flow:** Toàn bộ quá trình căn chỉnh không-thời gian được xử lý bằng các khối varlen attention và gated interpolation trên GPU.
- **Hai cấu hình tỉ lệ:** Hỗ trợ **Track A** (`×4` không gian, `×2` thời gian: `180×320 → 720×1280`) và **Track B** (`×2` không gian, `×2` thời gian: `360×640 → 720×1280`).
- **Nhẹ và tiết kiệm bộ nhớ:** Phiên bản mặc định `LiteST-K-Small-A` (`Configs/base_track_a.yaml`) có `6.697M` tham số, chạy ở `23.83 ms/frame` (`41.96 FPS`) và tiêu tốn `51.4 MB` VRAM khi suy luận trên Vid4.

| Cỡ mô hình | `c0` | `c_t` | `l_trunk` | `l_interp` | `H_q / H_kv` | Tham số (Track A) |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| `tiny` | 64 | 128 | 4 | 2 | 2 / 2 | ~2.34M |
| `small` *(chính thức)* | 64 | 192 | 6 | 3 | 3 / 3 | **6.697M** |
| `base` | 64 | 256 | 8 | 3 | 4 / 4 | ~11.55M |

---

## Kiến trúc hệ thống

`LiteST-K` đóng gói biến độ dài (varlen) theo lưới patch `4×4` (`48` kênh) và xử lý chung 3 khung hình đầu ra trong một decoder chia sẻ trọng số.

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

| Khối | Thành phần chính | Vai trò |
| :--- | :--- | :--- |
| **Stem & TrackEntry** | `PatchEmbed(48 → 64, k=3)` + residual `VarlenConv2d` + `TrackEntry` (`s=1` / `s=2`) | Trích xuất đặc trưng độ phân giải thấp và đưa Track A/B về cùng lưới trunk `45×80`. |
| **VarlenTrunk** | `6` block gồm `VarlenPEG`, `VarlenRMSNorm`, Fused 2D RoPE GQA, `SwiGLUMLP`; block lẻ bật Joint Pair Self-Attention kèm `frame_emb` | Học biểu diễn không gian và trao đổi thông tin trực tiếp giữa cặp `(I_t, I_{t+1})`. |
| **VarlenTemporalInterpolator** | `q_fuse` + `q_peg`, `kv_stride=1`, `3` block Fused 2D RoPE Cross-Attn + `SwiGLUMLP` | Sinh đặc trưng khung hình giữa `F_mid` không qua nén `kv_stride` để giữ chuyển động. |
| **Motion-Aware Gated Skip** | `mid_skip_gate` (`Linear(3*C0, 2*C0)` zero-init, `sigmoid`) | Trộn skip connection giữa `I_t` và `I_{t+1}` theo độ khác biệt chuyển động `|s_{t+1} - s_t|`. |
| **VarlenSharedDecoder** | `UpConv3 + PixelShuffle(×2)` + `SkipFuse` + `2× gdn_bidir` (`HORIZ`/`VERT`) + residual refine + `UpConv5 + PixelShuffle(×2)` | Tái tạo đồng thời `3B` khung hình với chi phí thấp hơn self-attention ở độ phân giải cao. |
| **Gated Midpoint Bicubic** | `mid_bic_conv` zero-init + `mid_bic_ps` + FP32 `sigmoid` | Pha trộn `bic_t` và `bic_t1` theo từng pixel cho frame giữa trước khi cộng phần dư. |
| **AuxLRHead** *(chỉ lúc train)* | `VarlenRMSNorm` + dự đoán LR midpoint phụ | Giám sát nhánh interpolator trong lúc huấn luyện, `0` chi phí khi inference. |

Quy trình huấn luyện sử dụng hai giai đoạn với hàm loss FP32 kết hợp `VarlenCharbonnierLoss`, `VarlenMultiScaleEdgeLoss` (`w_edge=0.05`), `VarlenFFTLoss` (`w_fft=0.02`), `loss_aux_lr` (`w_aux_lr=0.15`) và `VarlenTemporalConsistencyLoss` (`w_temp=0.05`, chỉ ở Stage 2).

---

## Hiệu năng và kết quả trực quan

Kết quả thực nghiệm của **`LiteST-K-Small-A` (`track_a_small_v2`)** sau `40,000` bước Stage 1 (`bijinc/vimeo-90k-medium`, `0.703 s/step`, `1329.4 MB` VRAM, `56` GradScaler skips = `0.14%`) và `3,000` bước Stage 2 (`danjacobellis/vimeo1080p`, `1.013 s/step`, `1382.2 MB` VRAM, `0` skips).

### Đánh giá Stage 1 và Stage 2

*(Với `LPIPS` và `tOF`, giá trị càng thấp càng tốt; `PSNR`/`SSIM` đo trên kênh Y với `crop_border=4`.)*

| Tập dữ liệu | Checkpoint | `PSNR_center` (dB) ↑ | `SSIM_center` ↑ | `PSNR_end` (dB) ↑ | `SSIM_end` ↑ | `LPIPS` ↓ | `tOF` ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Vimeo-T** (3,782 mẫu) | Stage 1 (`@40k`) | **30.554** | **0.8615** | **32.137** | **0.8815** | **0.2344** | **0.6366** |
| **Vimeo-T** (3,782 mẫu) | Stage 2 (`best@500`) | 30.544 | 0.8611 | 32.134 | 0.8814 | 0.2369 | 0.6479 |
| **Vid4** (237 mẫu) | Stage 1 (`@40k`) | 23.898 | **0.6519** | 24.136 | **0.6538** | **0.4589** | 0.2568 |
| **Vid4** (237 mẫu) | Stage 2 (`best@500`) | **23.899** | 0.6514 | 24.136 | 0.6535 | 0.4610 | **0.2564** |

> [!TIP]
> Với đánh giá tổng thể trên **Vimeo-T** và **Vid4**, checkpoint **`stage1/best`** (`@40k`) nhỉnh hơn hoặc ngang bằng `stage2/best` (`@500`) và nên được chọn làm checkpoint suy luận mặc định.

### So sánh với baseline đo cùng pipeline (Vid4, 237 mẫu)

| Mô hình | Params (M) | `PSNR_center` (dB) ↑ | `SSIM_center` ↑ | `LPIPS` ↓ | `tOF` ↓ | Latency median / p95 (ms) ↓ | FPS ↑ | Peak VRAM (MB) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LiteST-K-Small-A** *(Stage 2)* | 6.697 | **23.90** | **0.6514** | **0.4610** | **0.2564** | 23.83 / 24.84 | 41.96 | 51.4 |
| **Bicubic+4x** | 0.000 | 22.86 | 0.5665 | 0.5986 | 0.3032 | **1.10 / 1.19** | **906.78** | **20.9** |

### Đường cong huấn luyện

Stage 1 hội tụ đơn điệu tới bước `40,000` (`val PSNR = 30.347 dB`, `SSIM = 0.8435`). Stage 2 đạt đỉnh sớm ở bước `500–1,000` (`val PSNR = 30.900–30.902 dB` trên `vimeo1080p`) rồi trôi giảm nhẹ trên cả `val` lẫn `extra_val`.

<p align="center">
  <img src="Assets/track_a_small_v2/train_track_a_small_v2_stage1.png" alt="Đường cong loss và validation PSNR Stage 1" width="85%">
</p>

<p align="center">
  <img src="Assets/track_a_small_v2/train_track_a_small_v2_stage2.png" alt="Đường cong loss và validation PSNR Stage 2" width="85%">
</p>

### Hình ảnh trực quan hóa đầu ra

Các trường hợp tốt và sai số cao trên `Vid4` và `Vimeo-T` (Stage 1):

<p align="center">
  <img src="Assets/track_a_small_v2/eval_stage1_vid4_cases.png" alt="So sánh trực quan kết quả Stage 1 trên Vid4" width="85%">
</p>

<p align="center">
  <img src="Assets/track_a_small_v2/eval_stage1_vimeo_t_cases.png" alt="So sánh trực quan kết quả Stage 1 trên Vimeo-T" width="85%">
</p>

Kết quả suy luận mẫu từ cặp khung hình LR (`infer_inputs/frame0.png`, `frame1.png`):

<p align="center">
  <img src="Assets/track_a_small_v2/infer/sr_mid_t0.50.png" alt="Khung hình nội suy SR ở t=0.50" width="50%">
</p>

---

## Phân tích điểm yếu

- **Khoảng cách so với các phương pháp STVSR đa khung hình:** Trên `Vid4`, `LiteST-K-Small-A` (`23.90 dB` center / `24.14 dB` endpoints, `SSIM 0.652`) vẫn thấp hơn khoảng **`2.0–2.6 dB`** so với các kiến trúc công bố như `Zooming Slow-Mo`, `TMNet`, `RSTT-S/L` (thường ở vùng `~26.1–26.5 dB`, `SSIM ~0.796–0.805`). Trên `Vimeo-T`, mức `30.55 dB` center / `32.14 dB` endpoints cũng thấp hơn vùng `33.1–37.0 dB` của nhóm Fast/Medium/Slow trong các paper lớn.
- **Giới hạn đầu vào 2 khung hình:** Việc chỉ nhận `(I_t, I_{t+1})` khiến mô hình không có ngữ cảnh chuyển động dài hạn (4–7 khung hình hoặc trạng thái hồi quy liên chuỗi), dẫn tới hạn chế ở vùng chuyển động lớn và vật thể bị che khuất.
- **Bão hòa trần tại Stage 1 và ngân sách train ngắn:** Trên đường cong validation Stage 1, mức tăng ở `38k → 40k` chỉ còn `+0.003 dB` (`30.344 → 30.347 dB`). Ngoài ra `40k` steps trên subset `vimeo-90k-medium` còn khá ngắn so với các bài báo huấn luyện `200k–600k` iterations trên full septuplet.
- **Trôi miền (domain drift) ở Stage 2:** Khi chuyển sang `vimeo1080p` (`PSNR_end ≈ 38.65 dB` so với `31.69 dB` trên Vimeo90k) với `lr_stage2 = 2e-5` (cao gấp `20×` learning rate cuối của Stage 1 là `1e-6`), `grad_norm` tăng từ `0.039` lên `0.14–0.51` và `ExtraVal` giảm đơn điệu từ `30.347 dB` về `30.270 dB`.
- **Khác biệt cách đo và degradation:** Các paper thường báo cáo trung bình toàn bộ khung hình (gồm endpoint vốn nét hơn `center` tới `+1.58 dB` trên Vimeo-T) và có thể khác nhau nhỏ về quy trình tạo LR (`bicubic` downscale).

> [!NOTE]
> Nếu chỉ tinh chỉnh nhẹ Stage 2 (giảm `lr_stage2`, trộn dữ liệu Vimeo90k, cân lại `w_temp`), cải thiện kỳ vọng chủ yếu là chặn drift và nhích nhẹ `~0.02–0.15 dB`. Muốn thu hẹp đáng kể khoảng cách với RSTT/TMNet cần mở rộng ngữ cảnh thời gian (multi-frame hoặc recurrent state), kiểm chứng lại degradation và tăng ngân sách huấn luyện.

---

## Cài đặt và sử dụng

### Cài đặt môi trường

Yêu cầu Python `>= 3.10` và GPU NVIDIA hỗ trợ CUDA / PyTorch `>= 2.0.0`.

```bash
git clone https://github.com/CBG6682/LiveST.git
cd LiveST
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

### Huấn luyện (`Scripts/train.py`)

```bash
# Stage 1: pretrain trên dữ liệu đã tiền xử lý
python Scripts/train.py \
  --config Configs/base_track_a.yaml \
  --stage 1 \
  --data-dir data/vimeo_medium \
  --val-dir data/vimeo_medium \
  --ckpt-dir Checkpoints \
  --assets-dir Assets

# Stage 2: warm-start từ stage1/best trên vimeo1080p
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

### Đánh giá và trực quan hóa (`Scripts/eval.py`)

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

### Suy luận từ cặp khung hình LR (`Scripts/infer.py`)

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

### Benchmark và notebook

```bash
python Benchmark/bench_stvsr.py \
  --config Configs/base_track_a.yaml \
  --ckpt Checkpoints/track_a/small/track_a_small_v2/stage1/best \
  --data-dir data/vid4 \
  --out-dir Assets/bench
```

Dự án cũng đi kèm `probe.ipynb` (kiểm tra nhanh và tiền xử lý) và `demo.ipynb` (chạy trọn pipeline Stage 1, Stage 2, đánh giá và benchmark trên môi trường cloud như Kaggle).

---

## Cấu trúc dự án

```text
LiveST/
├── Assets/                  # Biểu đồ loss, ảnh trực quan eval và mẫu infer
├── Benchmark/               # Đo baseline, decoder mixer, codec và STVSR Pareto
├── Configs/                 # Cấu hình YAML cho Track A/B, model size và smoke test
├── Docs/                    # Giao thức đánh giá và ghi chú tham chiếu
├── LiveST/
│   ├── Data/                # Tiền xử lý, dataset parquet và varlen token packing
│   ├── Engine/              # Checkpoint, trainer và evaluator streaming
│   ├── Models/              # LiteST-K wrapper và factory
│   ├── Modules/             # Trunk, interpolator, decoder, norm/MLP và losses
│   └── Utils/               # Config, environment, HF sync, metrics và visualize
├── Scripts/                 # CLI train, eval, infer, preprocess và smoke test
├── Tests/                   # Kiểm thử đơn vị và hồi quy (pytest)
├── probe.ipynb              # Notebook kiểm thử nhanh trước khi chạy dài
├── demo.ipynb               # Notebook pipeline huấn luyện & đánh giá chính thức
├── pyproject.toml
└── requirements.txt
```

---

## Giấy phép

Kho mã nguồn hiện chưa đính kèm tệp `LICENSE`. Vui lòng liên hệ tác giả trước khi sử dụng lại cho mục đích phân phối hoặc thương mại.
