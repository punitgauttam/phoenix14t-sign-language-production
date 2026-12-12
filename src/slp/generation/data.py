"""Frame/pose data for the generation network -- PHOENIX14T alternative track.

DEVIATION (SMILE is access-restricted, docs/DATA_ACCESS.md): the paper trains the
generator on SMILE Kinect colour frames (40 signers, 90k it) and fine-tunes on one
signer (10k it).  We train on PHOENIX14T *train* frames (9 signers) and fine-tune
on one PHOENIX signer.  All choices below are category C.

Cache (built once by ``scripts/build_frame_cache.py``):
  frames.u8   : memmap uint8 [N,128,128,3] RGB; frame = 210x260 padded to 260x260
                (edge replicate, centred) and resized to 128x128 (INTER_AREA)
  index.npz   : sample name, frame index, signer, split per cached frame,
                COCO-18 keypoints mapped to our 10 joints in 128x128 coordinates
  Temporal stride ``stride`` (default 4) -- adjacent frames are near duplicates.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from slp.pose.heatmap import binary_heatmap, to_square_frame
from slp.pose.joints import COCO18_TO_OURS, J

SIZE = 128


def square_resize(img_bgr: np.ndarray, size: int = SIZE) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    sq = cv2.copyMakeBorder(img_bgr, top, s - h - top, left, s - w - left, cv2.BORDER_REPLICATE)
    return cv2.cvtColor(cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def keypoints_to_128(kp18: np.ndarray, h: int = 260, w: int = 210) -> np.ndarray:
    """[T,18,3] raw OpenPose -> [T,10,3] (x,y in 128px square frame, conf)."""
    k = kp18[:, COCO18_TO_OURS].astype(np.float32)
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2   # integer offsets, identical to square_resize
    xy = (k[..., :2] + np.array([left, top], np.float32)) * (SIZE / s)
    return np.concatenate([xy, k[..., 2:3]], -1)


def raw_xy_to_128(xy: np.ndarray, h: int = 260, w: int = 210) -> np.ndarray:
    """Affine map of raw PHOENIX pixel coords (any [...,2]) to the 128-px square frame."""
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    return (xy[..., :2] + np.array([left, top], np.float32)) * (SIZE / s)


def choose_base_frames(index: Dict[str, np.ndarray], split: str = "train") -> Dict[str, int]:
    """Per signer: a 'rest' frame = all 10 joints detected and both wrists lowest
    (largest min wrist y) among train frames.  Paper: 'an image of a signer in a
    base pose (not signing)'."""
    out = {}
    kp = index["kp"]
    ok = np.isfinite(kp[..., 0]).all(1) & (index["split"] == split)
    lw = np.minimum(kp[:, J["r_wrist"], 1], kp[:, J["l_wrist"], 1])
    for sg in np.unique(index["signer"]):
        m = np.where(ok & (index["signer"] == sg))[0]
        if len(m) == 0:
            continue
        out[str(sg)] = int(m[np.argmax(lw[m])])
    return out


class FrameCache:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        meta = json.loads((self.root / "meta.json").read_text(encoding="utf-8"))
        self.n = meta["n"]
        self.frames = np.memmap(self.root / "frames.u8", np.uint8, "r", shape=(self.n, SIZE, SIZE, 3))
        z = np.load(self.root / "index.npz", allow_pickle=True)
        self.index = {k: z[k] for k in z.files}
        self.base = {k: int(v) for k, v in json.loads((self.root / "base_frames.json").read_text(encoding="utf-8")).items()}


def to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 127.5 - 1.0


class PoseFrameDataset(Dataset):
    """(base image, target image, heat map) triples from the cache."""

    def __init__(self, cache: FrameCache, split: str = "train", signers: Optional[Sequence[str]] = None,
                 radius: float = 3.0, require_joints: Sequence[str] = ("neck", "r_shoulder", "l_shoulder"),
                 hflip: bool = False):
        ix = cache.index
        m = ix["split"] == split
        if signers is not None:
            m &= np.isin(ix["signer"], list(signers))
        for jn in require_joints:
            m &= np.isfinite(ix["kp"][:, J[jn], 0])
        m &= np.isin(ix["signer"], list(cache.base.keys()))
        self.ids = np.where(m)[0]
        self.cache, self.radius, self.hflip = cache, radius, hflip

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        k = self.ids[i]
        c = self.cache
        sg = str(c.index["signer"][k])
        tgt = c.frames[k]
        base = c.frames[c.base[sg]]
        hm = binary_heatmap(c.index["kp"][k, :, :2], SIZE, self.radius)
        return to_tensor(base), to_tensor(tgt), torch.from_numpy(hm).float(), int(k)
