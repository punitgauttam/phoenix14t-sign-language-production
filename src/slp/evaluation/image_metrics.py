"""Supplementary generation metrics (the paper reports none; see docs/EVALUATION.md).

* SSIM / PSNR (skimage) on 128x128 RGB in [0,255]: pixel/structure similarity
  to the GT frame of the same signer and pose.  Sensitive to small
  misalignments; blurry outputs can score well.
* LPIPS (AlexNet, v0.1): learned perceptual distance, lower = more similar.
* Pose adherence: OpenPose re-detection on the generated frame vs the
  conditioning joints: mean joint error (px in 128 frame) over joints detected
  in both, PCK@r (fraction within r px), detection rate.  Measures whether the
  image *shows* the requested pose, not whether the signing is linguistically
  correct.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def ssim_psnr(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """a, b: uint8 [H,W,3]."""
    return {"ssim": float(structural_similarity(a, b, channel_axis=2, data_range=255)),
            "psnr": float(peak_signal_noise_ratio(a, b, data_range=255))}


class LPIPS:
    def __init__(self, device):
        import lpips
        self.m = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> np.ndarray:
        """x, y in [-1,1], [B,3,H,W]."""
        return self.m(x.to(self.device), y.to(self.device)).flatten().cpu().numpy()


def pose_adherence(pred: np.ndarray, cond: np.ndarray, radii: Sequence[float] = (3.0, 6.0)) -> Dict[str, float]:
    """pred, cond: [N,J,2] (NaN = missing)."""
    d = np.linalg.norm(pred - cond, axis=-1)
    both = np.isfinite(d)
    cond_ok = np.isfinite(cond[..., 0])
    out = {"mje_px": float(np.nanmean(d)) if both.any() else float("nan"),
           "detect_rate": float(both.sum() / max(cond_ok.sum(), 1))}
    for r in radii:
        out[f"pck@{r:g}"] = float(((d <= r) & both).sum() / max(cond_ok.sum(), 1))
    return out
