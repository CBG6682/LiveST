"""STVSR evaluation metrics computed strictly in FP32 (PSNR, SSIM, LPIPS, tOF)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def _ensure_chw_float32(img: Tensor) -> Tensor:
    """Validate and convert `(3, H, W)` or `(1, H, W)` image tensor to FP32 in `[0, 1]`."""
    if img.ndim == 4 and img.shape[0] == 1:
        img = img.squeeze(0)
    if img.ndim != 3 or img.shape[0] not in (1, 3):
        raise ValueError(f"Expected image tensor of shape (C, H, W) with C in {{1, 3}}, got {tuple(img.shape)}.")
    if img.dtype == torch.uint8:
        return img.to(dtype=torch.float32) / 255.0
    return img.to(dtype=torch.float32).clamp(0.0, 1.0)


def _crop_border(img: Tensor, crop_border: int) -> Tensor:
    """Remove `crop_border` pixels from each spatial edge of a `(C, H, W)` tensor."""
    if crop_border <= 0:
        return img
    _, h, w = img.shape
    if h <= 2 * crop_border or w <= 2 * crop_border:
        return img
    return img[:, crop_border : h - crop_border, crop_border : w - crop_border]


def rgb_to_ycbcr_y(img: Tensor) -> Tensor:
    """Convert RGB `[0, 1]` image tensor `(3, H, W)` or `(B, 3, H, W)` to ITU-R BT.601 Y channel.

    Uses standard VideoINR / SAFA / MATLAB-compatible Y formula normalized to `[0, 1]`.
    """
    x = img.to(dtype=torch.float32)
    if x.ndim == 3:
        if x.shape[0] == 1:
            return x
        r, g, b = x[0:1], x[1:2], x[2:3]
    elif x.ndim == 4:
        if x.shape[1] == 1:
            return x
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    else:
        raise ValueError(f"Expected 3D or 4D RGB tensor, got shape {tuple(img.shape)}.")

    # ITU-R BT.601 luma coefficients with [16, 235] studio range normalized to [0, 1].
    y = (65.481 * r + 128.553 * g + 24.966 * b + 16.0) / 255.0
    return y.clamp(0.0, 1.0)


def compute_psnr(
    pred: Tensor,
    target: Tensor,
    crop_border: int = 0,
    use_y_channel: bool = True,
) -> float:
    """Compute FP32 PSNR (in dB) between predicted and target images in `[0, 1]`.

    Shape:
        pred, target: [3, H, W] or [1, H, W] (float or uint8)
        returns: float (dB)
    """
    p = _ensure_chw_float32(pred)
    t = _ensure_chw_float32(target)
    if p.shape != t.shape:
        raise ValueError(f"PSNR shape mismatch: pred {tuple(p.shape)} vs target {tuple(t.shape)}.")

    if use_y_channel and p.shape[0] == 3:
        p = rgb_to_ycbcr_y(p)
        t = rgb_to_ycbcr_y(t)

    p = _crop_border(p, crop_border)
    t = _crop_border(t, crop_border)

    mse = float(torch.mean((p - t) ** 2).item())
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10(1.0 / mse))


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device) -> Tensor:
    """Create a normalized 2D Gaussian kernel `[C, 1, K, K]` in FP32."""
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - (window_size - 1) / 2.0
    g1d = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.view(1, 1, window_size, window_size).expand(channels, 1, window_size, window_size).contiguous()


def compute_ssim(
    pred: Tensor,
    target: Tensor,
    crop_border: int = 0,
    use_y_channel: bool = True,
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Compute FP32 SSIM between predicted and target images in `[0, 1]`.

    Shape:
        pred, target: [3, H, W] or [1, H, W] (float or uint8)
        returns: float in [-1, 1]
    """
    p = _ensure_chw_float32(pred)
    t = _ensure_chw_float32(target)
    if p.shape != t.shape:
        raise ValueError(f"SSIM shape mismatch: pred {tuple(p.shape)} vs target {tuple(t.shape)}.")

    if use_y_channel and p.shape[0] == 3:
        p = rgb_to_ycbcr_y(p)
        t = rgb_to_ycbcr_y(t)

    p = _crop_border(p, crop_border).unsqueeze(0)
    t = _crop_border(t, crop_border).unsqueeze(0)

    _, c, h, w = p.shape
    eff_win = min(window_size, h, w)
    if eff_win % 2 == 0:
        eff_win = max(1, eff_win - 1)
    if eff_win < 3:
        diff = torch.mean(torch.abs(p - t)).item()
        return float(max(0.0, 1.0 - diff))

    window = _gaussian_window(eff_win, sigma, c, p.device)
    mu_p = F.conv2d(p, window, padding=0, groups=c)
    mu_t = F.conv2d(t, window, padding=0, groups=c)

    mu_p2 = mu_p * mu_p
    mu_t2 = mu_t * mu_t
    mu_pt = mu_p * mu_t

    sigma_p2 = F.conv2d(p * p, window, padding=0, groups=c) - mu_p2
    sigma_t2 = F.conv2d(t * t, window, padding=0, groups=c) - mu_t2
    sigma_pt = F.conv2d(p * t, window, padding=0, groups=c) - mu_pt

    c1 = 0.01**2
    c2 = 0.03**2
    num = (2.0 * mu_pt + c1) * (2.0 * sigma_pt + c2)
    den = (mu_p2 + mu_t2 + c1) * (sigma_p2 + sigma_t2 + c2)
    ssim_map = num / (den + 1e-12)
    return float(ssim_map.mean().item())


class LPIPSMetric:
    """Lazy-loaded AlexNet LPIPS perceptual distance metric."""

    def __init__(self, net: str = "alex", device: torch.device | str | None = None) -> None:
        self.net = net
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            try:
                import lpips
            except ImportError as exc:
                raise ImportError(
                    "LPIPSMetric requires the `lpips` package. Install it via `pip install lpips`."
                ) from exc
            model = lpips.LPIPS(net=self.net, verbose=False)
            model.eval()
            model.to(self.device)
            self._model = model
        return self._model

    @torch.inference_mode()
    def __call__(self, pred: Tensor, target: Tensor, crop_border: int = 0) -> float:
        """Compute LPIPS distance between two `(3, H, W)` RGB images in `[0, 1]`."""
        model = self._ensure_model()
        p = _crop_border(_ensure_chw_float32(pred), crop_border)
        t = _crop_border(_ensure_chw_float32(target), crop_border)
        if p.shape[0] == 1:
            p = p.expand(3, -1, -1)
            t = t.expand(3, -1, -1)

        # LPIPS expects inputs scaled to [-1, 1] with shape [B, 3, H, W].
        p_in = (p * 2.0 - 1.0).unsqueeze(0).to(device=self.device, dtype=torch.float32)
        t_in = (t * 2.0 - 1.0).unsqueeze(0).to(device=self.device, dtype=torch.float32)
        dist = model(p_in, t_in)
        return float(dist.item())


def _to_gray_uint8(img: Tensor) -> np.ndarray:
    """Convert `(3, H, W)` `[0, 1]` tensor to `(H, W)` uint8 grayscale NumPy array."""
    y = rgb_to_ycbcr_y(_ensure_chw_float32(img)).squeeze(0).detach().cpu().numpy()
    return np.clip(np.round(y * 255.0), 0, 255).astype(np.uint8)


def compute_warping_error(
    pred_frames: Sequence[Tensor],
    gt_frames: Sequence[Tensor] | None = None,
) -> float:
    """Compute temporal optical-flow consistency error (tOF) across a video sequence.

    Uses OpenCV Farneback dense optical flow to compare consecutive motion fields between
    `pred_frames` and `gt_frames` (when provided). Without `gt_frames`, computes mean
    photometric warping error between consecutive predicted frames.
    """
    if len(pred_frames) < 2:
        return 0.0

    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "compute_warping_error requires `opencv-python-headless`."
        ) from exc

    errors: list[float] = []
    if gt_frames is not None:
        if len(gt_frames) != len(pred_frames):
            raise ValueError(
                f"Length mismatch: pred_frames ({len(pred_frames)}) vs gt_frames ({len(gt_frames)})."
            )
        for i in range(len(pred_frames) - 1):
            p0 = _to_gray_uint8(pred_frames[i])
            p1 = _to_gray_uint8(pred_frames[i + 1])
            g0 = _to_gray_uint8(gt_frames[i])
            g1 = _to_gray_uint8(gt_frames[i + 1])

            flow_p = cv2.calcOpticalFlowFarneback(
                p0, p1, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            flow_g = cv2.calcOpticalFlowFarneback(
                g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            mag = np.linalg.norm(flow_p - flow_g, axis=-1)
            errors.append(float(np.mean(mag)))
    else:
        for i in range(len(pred_frames) - 1):
            p0 = _to_gray_uint8(pred_frames[i])
            p1 = _to_gray_uint8(pred_frames[i + 1])
            flow = cv2.calcOpticalFlowFarneback(
                p0, p1, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            h, w = p0.shape
            grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
            map_x = (grid_x + flow[..., 0]).astype(np.float32)
            map_y = (grid_y + flow[..., 1]).astype(np.float32)
            warped = cv2.remap(p1, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            errors.append(float(np.mean(np.abs(p0.astype(np.float32) - warped.astype(np.float32))) / 255.0))

    return float(np.mean(errors)) if errors else 0.0
