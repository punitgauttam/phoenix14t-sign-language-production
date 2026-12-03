"""OpenPose COCO-18 body network (Cao et al. 2017) in PyTorch + single-person decoding.

Architecture: standard OpenPose COCO model (VGG-19 conv1_1..conv4_2, conv4_3_CPM,
conv4_4_CPM, 6 two-branch stages; L1 = 38 PAF channels, L2 = 19 heatmaps).
Layer names match the caffemodel converted to PyTorch (``body_pose_model.pth``,
obtained from huggingface.co/lllyasviel/Annotators; sha256 25a948c1...).  This
module is our own definition; no third-party code is copied.

Pre-processing as the CMU demo: BGR uint8 -> x/256 - 0.5, resize so the image
height equals ``boxsize`` (368) times scale, pad right/bottom to a multiple of 8
with value 128.

Decoding (C -- engineering decision): PHOENIX14T frames contain exactly one
interpreter, so instead of the multi-person PAF parser we take, per joint, the
maximum of the (upsampled, Gaussian-smoothed, sigma=3 as in the demo) heatmap;
confidence = peak value; joints with confidence < ``thr`` (0.1, demo ``thre1``)
are marked missing.  ``tests/test_pose.py`` covers the decoding on synthetic maps.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(spec: Sequence[Tuple[str, int, int, int]], relu_last: bool) -> nn.Sequential:
    """spec: (name, in, out, k).  'pool' entries -> maxpool."""
    layers = []
    for i, (name, cin, cout, k) in enumerate(spec):
        if name.startswith("pool"):
            layers.append((name, nn.MaxPool2d(2, 2)))
            continue
        layers.append((name, nn.Conv2d(cin, cout, k, 1, k // 2)))
        if i < len(spec) - 1 or relu_last:
            layers.append((name + "_relu", nn.ReLU(inplace=True)))
    from collections import OrderedDict
    return nn.Sequential(OrderedDict(layers))


class OpenPoseBody(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = _block([
            ("conv1_1", 3, 64, 3), ("conv1_2", 64, 64, 3), ("pool1", 0, 0, 0),
            ("conv2_1", 64, 128, 3), ("conv2_2", 128, 128, 3), ("pool2", 0, 0, 0),
            ("conv3_1", 128, 256, 3), ("conv3_2", 256, 256, 3), ("conv3_3", 256, 256, 3),
            ("conv3_4", 256, 256, 3), ("pool3", 0, 0, 0),
            ("conv4_1", 256, 512, 3), ("conv4_2", 512, 512, 3),
            ("conv4_3_CPM", 512, 256, 3), ("conv4_4_CPM", 256, 128, 3)], relu_last=True)
        self.stages = nn.ModuleList()
        for s in range(1, 7):
            br = []
            for L, nout in (("L1", 38), ("L2", 19)):
                if s == 1:
                    spec = [(f"conv5_1_CPM_{L}", 128, 128, 3), (f"conv5_2_CPM_{L}", 128, 128, 3),
                            (f"conv5_3_CPM_{L}", 128, 128, 3), (f"conv5_4_CPM_{L}", 128, 512, 1),
                            (f"conv5_5_CPM_{L}", 512, nout, 1)]
                else:
                    spec = [(f"Mconv1_stage{s}_{L}", 185, 128, 7)] + \
                           [(f"Mconv{i}_stage{s}_{L}", 128, 128, 7) for i in range(2, 6)] + \
                           [(f"Mconv6_stage{s}_{L}", 128, 128, 1), (f"Mconv7_stage{s}_{L}", 128, nout, 1)]
                br.append(_block(spec, relu_last=False))
            self.stages.append(nn.ModuleList(br))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f = self.backbone(x)
        paf, hm = self.stages[0][0](f), self.stages[0][1](f)
        for st in self.stages[1:]:
            inp = torch.cat([paf, hm, f], 1)
            paf, hm = st[0](inp), st[1](inp)
        return paf, hm

    def load_caffe_converted(self, path: str) -> None:
        sd = torch.load(path, map_location="cpu", weights_only=True)
        own = {}
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Conv2d):
                short = name.split(".")[-1]
                own[name + ".weight"] = sd[short + ".weight"]
                own[name + ".bias"] = sd[short + ".bias"]
        missing = set(self.state_dict()) - set(own)
        if missing:
            raise KeyError(f"unmapped params: {sorted(missing)[:5]}")
        if len(own) != len(sd):
            raise KeyError(f"weight count mismatch {len(own)} vs {len(sd)}")
        self.load_state_dict(own)


def _gauss_kernel(sigma: float, device) -> torch.Tensor:
    r = int(4 * sigma + 0.5)   # scipy.ndimage truncate=4.0
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


class OpenPoseExtractor:
    """Batched single-person keypoint extraction on equally-sized frames."""

    def __init__(self, weights: str, device: Optional[torch.device] = None, boxsize: int = 368,
                 scale: float = 1.0, thr: float = 0.1, sigma: float = 3.0, half: bool = True):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = OpenPoseBody()
        self.net.load_caffe_converted(weights)
        self.net.eval().to(self.device)
        self.half = half and self.device.type == "cuda"
        if self.half:
            self.net.half()
        self.boxsize, self.scale, self.thr, self.sigma = boxsize, scale, thr, sigma
        self.kernel = _gauss_kernel(sigma, self.device)

    @torch.no_grad()
    def heatmaps(self, frames_bgr: np.ndarray) -> torch.Tensor:
        """frames: [N,H,W,3] uint8 BGR -> heatmaps [N,19,H,W] at input resolution (float32)."""
        N, H, W, _ = frames_bgr.shape
        x = torch.from_numpy(frames_bgr).to(self.device).permute(0, 3, 1, 2).float()
        m = self.scale * self.boxsize / H
        h2, w2 = int(round(H * m)), int(round(W * m))
        x = F.interpolate(x, size=(h2, w2), mode="bicubic", align_corners=False)
        ph, pw = (8 - h2 % 8) % 8, (8 - w2 % 8) % 8
        x = F.pad(x, (0, pw, 0, ph), value=128.0)
        x = x / 256.0 - 0.5
        if self.half:
            x = x.half()
        _, hm = self.net(x)
        hm = hm.float()
        hm = F.interpolate(hm, scale_factor=8, mode="bicubic", align_corners=False)
        hm = hm[:, :, :h2, :w2]
        hm = F.interpolate(hm, size=(H, W), mode="bicubic", align_corners=False)
        return hm

    @torch.no_grad()
    def smooth(self, hm: torch.Tensor) -> torch.Tensor:
        k = self.kernel
        C = hm.shape[1]
        r = k.numel() // 2
        x = F.pad(hm, (r, r, r, r), mode="reflect")
        x = F.conv2d(x, k.view(1, 1, 1, -1).expand(C, 1, 1, -1), groups=C)
        x = F.conv2d(x, k.view(1, 1, -1, 1).expand(C, 1, -1, 1), groups=C)
        return x

    @torch.no_grad()
    def __call__(self, frames_bgr: np.ndarray) -> np.ndarray:
        """Returns [N,18,3] (x, y, confidence); missing joints have conf 0 and x=y=nan."""
        hm = self.smooth(self.heatmaps(frames_bgr))[:, :18]
        return decode_peaks(hm, self.thr)


def decode_peaks(hm: torch.Tensor, thr: float) -> np.ndarray:
    N, C, H, W = hm.shape
    flat = hm.reshape(N, C, -1)
    conf, idx = flat.max(-1)
    ys, xs = (idx // W).float(), (idx % W).float()
    out = torch.stack([xs, ys, conf], -1).cpu().numpy().astype(np.float32)
    miss = out[..., 2] < thr
    out[miss, 0] = np.nan
    out[miss, 1] = np.nan
    out[miss, 2] = 0.0
    return out
