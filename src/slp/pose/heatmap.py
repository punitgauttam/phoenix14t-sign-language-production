"""128x128x10 binary skeletal heat map (Stoll et al. Sec. 3.3.1).

A: the skeleton is given to the network as a 128x128x10 *binary* heat map
(10 channels = 10 joints).  C: each channel is 1 inside a disc of ``radius``
pixels around the joint and 0 elsewhere; a missing joint gives an all-zero
channel.  Coordinates are expected in the 128x128 image frame.
"""
from __future__ import annotations

import numpy as np


def binary_heatmap(joints_xy: np.ndarray, size: int = 128, radius: float = 3.0) -> np.ndarray:
    """joints_xy: [J,2] in pixel coords of a ``size`` x ``size`` image -> [J,size,size] uint8."""
    J = joints_xy.shape[0]
    yy, xx = np.mgrid[0:size, 0:size]
    out = np.zeros((J, size, size), np.uint8)
    for j in range(J):
        x, y = joints_xy[j, 0], joints_xy[j, 1]
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        out[j] = ((xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2)
    return out


def to_square_frame(xy: np.ndarray, h: int, w: int, size: int = 128) -> np.ndarray:
    """Map coordinates of an (h, w) frame, centre-padded to a square, to ``size``px."""
    s = max(h, w)
    off = np.array([(s - w) / 2.0, (s - h) / 2.0])
    return (xy[..., :2] + off) * (size / s)
