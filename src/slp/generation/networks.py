"""Pose-conditioned sign generation network (Stoll et al. Sec. 3.3, Fig. 2).

Channel/size bookkeeping read directly from Figure 2 (category A):

Encoder E (input: base-pose image 128x128x3, binary heat map H 128x128x10)
  128x128x3 -> concat H            128x128x13
  conv                              64x64x64   -> concat H(64)   64x64x74
  conv                              32x32x128  -> concat H(32)   32x32x138
  conv                              16x16x256  -> concat H(16)   16x16x266
  conv                               8x8x512   -> concat H(8)     8x8x522
  conv                               4x4x1024  -> concat H(4)     4x4x1034
  FC 1x8192 -> FC 1x200;  H (original size) -> FC -> 1x100;  concat -> 1x300
Generator G
  1x300 -> deconv 4x4x1024 -> concat skip(4x4x1034)  4x4x2058
  deconv 8x8x512   -> concat skip(8x8x522)    8x8x1034
  deconv 16x16x256 -> concat skip(16x16x266) 16x16x522
  deconv 32x32x128 -> concat skip(32x32x138) 32x32x266
  deconv 64x64x64  -> concat skip(64x64x74)  64x64x138
  resize-conv      -> 128x128x3

The heat-map embedding size 100 is implied by 300 - 200 (A, from the figure).
Category C (not specified; DCGAN design rules [Radford et al.] which the paper
says it adapted): 4x4 stride-2 (de)convolutions, BatchNorm except on the first
encoder conv / output layers, LeakyReLU(0.2) in E and D, ReLU in G, tanh output,
nearest-neighbour x2 upsampling + 3x3 conv for the resize-convolution, heat-map
resizing by integer-factor max-pooling (keeps the map binary and small joint
discs never vanish), LeakyReLU after the FC layers.  Discriminator architecture is
not described beyond its inputs (base-pose image, real/generated image, heat
map): DCGAN conv stack 64-128-256-512-512 on the 16-channel concatenation,
then a linear real/fake logit.
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def resize_heatmap(h: torch.Tensor, size: int) -> torch.Tensor:
    """Binary map downsampling that preserves small blobs: max-pool by integer factor."""
    k = h.shape[-1] // size
    return F.max_pool2d(h, k) if k > 1 else h


class Encoder(nn.Module):
    def __init__(self, img_ch: int = 3, hm_ch: int = 10, widths=(64, 128, 256, 512, 1024),
                 fc1: int = 8192, img_emb: int = 200, hm_emb: int = 100, size: int = 128):
        super().__init__()
        self.hm_ch, self.size = hm_ch, size
        convs, cin = [], img_ch + hm_ch
        for i, w in enumerate(widths):
            layers = [nn.Conv2d(cin, w, 4, 2, 1, bias=(i == 0))]
            if i > 0:
                layers.append(nn.BatchNorm2d(w))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            convs.append(nn.Sequential(*layers))
            cin = w + hm_ch
        self.convs = nn.ModuleList(convs)
        bott = size // 2 ** len(widths)
        self.fc1 = nn.Linear(cin * bott * bott, fc1)
        self.fc2 = nn.Linear(fc1, img_emb)
        self.fc_hm = nn.Linear(hm_ch * size * size, hm_emb)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, img: torch.Tensor, hm: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        x = torch.cat([img, hm], 1)                     # 128x128x13
        skips = []
        for conv in self.convs:
            x = conv(x)
            x = torch.cat([x, resize_heatmap(hm, x.shape[-1])], 1)
            skips.append(x)                             # 64x64x74 ... 4x4x1034
        z_img = self.act(self.fc2(self.act(self.fc1(x.flatten(1)))))
        z_hm = self.act(self.fc_hm(hm.flatten(1)))
        return torch.cat([z_img, z_hm], 1), skips       # 1x300


class Generator(nn.Module):
    def __init__(self, z_dim: int = 300, hm_ch: int = 10, widths=(1024, 512, 256, 128, 64),
                 out_ch: int = 3, use_skips: bool = True):
        super().__init__()
        self.use_skips = use_skips
        enc_w = list(reversed(widths))                  # encoder widths 64..1024
        skip_ch = [w + hm_ch for w in reversed(enc_w)]  # 1034, 522, 266, 138, 74
        self.fc = nn.Sequential(nn.ConvTranspose2d(z_dim, widths[0], 4, 1, 0, bias=False),
                                nn.BatchNorm2d(widths[0]), nn.ReLU(True))   # 4x4x1024
        ups = []
        cin = widths[0] + (skip_ch[0] if use_skips else 0)
        for i, w in enumerate(widths[1:]):
            ups.append(nn.Sequential(nn.ConvTranspose2d(cin, w, 4, 2, 1, bias=False),
                                     nn.BatchNorm2d(w), nn.ReLU(True)))
            cin = w + (skip_ch[i + 1] if use_skips else 0)
        self.ups = nn.ModuleList(ups)
        self.out = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                 nn.Conv2d(cin, out_ch, 3, 1, 1), nn.Tanh())

    def forward(self, z: torch.Tensor, skips: List[torch.Tensor]) -> torch.Tensor:
        sk = list(reversed(skips))                      # 4x4 first
        x = self.fc(z[:, :, None, None])
        if self.use_skips:
            x = torch.cat([x, sk[0]], 1)                # 4x4x2058
        for i, up in enumerate(self.ups):
            x = up(x)
            if self.use_skips:
                x = torch.cat([x, sk[i + 1]], 1)
        return self.out(x)                              # 128x128x3


class EncoderGenerator(nn.Module):
    """E and G trained jointly as 'the generator' (paper Sec. 3.3.3)."""

    def __init__(self, hm_ch: int = 10, use_skips: bool = True, fc1: int = 8192):
        super().__init__()
        self.E = Encoder(hm_ch=hm_ch, fc1=fc1)
        self.G = Generator(hm_ch=hm_ch, use_skips=use_skips)

    def forward(self, base_img: torch.Tensor, hm: torch.Tensor) -> torch.Tensor:
        z, skips = self.E(base_img, hm)
        return self.G(z, skips)


class Discriminator(nn.Module):
    """D(I_bp, I_tp, H_sk) -> real/fake logit (architecture: category C)."""

    def __init__(self, hm_ch: int = 10, widths=(64, 128, 256, 512, 512), size: int = 128):
        super().__init__()
        layers, cin = [], 3 + 3 + hm_ch
        for i, w in enumerate(widths):
            layers += [nn.Conv2d(cin, w, 4, 2, 1, bias=(i == 0))]
            if i > 0:
                layers.append(nn.BatchNorm2d(w))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            cin = w
        self.net = nn.Sequential(*layers)
        s = size // 2 ** len(widths)
        self.fc = nn.Linear(cin * s * s, 1)

    def forward(self, base_img, img, hm) -> torch.Tensor:
        x = self.net(torch.cat([base_img, img, hm], 1))
        return self.fc(x.flatten(1)).squeeze(1)


def init_dcgan(m: nn.Module) -> None:
    """DCGAN init: N(0, 0.02) conv weights, BN gamma N(1, 0.02)."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


def discriminator_loss(d_real: torch.Tensor, d_fake: torch.Tensor) -> torch.Tensor:
    """Eq. (7): L_ce(D(real),1) + L_ce(D(fake),0)."""
    return (F.binary_cross_entropy_with_logits(d_real, torch.ones_like(d_real)) +
            F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake)))


def generator_loss(d_fake: torch.Tensor, fake: torch.Tensor, real: torch.Tensor,
                   lambda_pix: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Eq. (8)-(10): L_gen = L_ga + lambda * L_pix,  lambda = 1 in the paper.
    L_pix = mean absolute difference (mean vs sum is not specified: C)."""
    l_ga = F.binary_cross_entropy_with_logits(d_fake, torch.ones_like(d_fake))
    l_pix = (fake - real).abs().mean()
    return l_ga + lambda_pix * l_pix, l_ga, l_pix
