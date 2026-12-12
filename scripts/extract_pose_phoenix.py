#!/usr/bin/env python
"""Run OpenPose (COCO-18 body, single-person decoding) over PHOENIX14T frames.

Output: one shard file per ``--shard-size`` samples:
  {out}/{split}/shard_{k:04d}.npz   keys = sample names, value = float16 [T,18,3] (x, y, conf)
plus {out}/{split}/manifest.json.  Re-running skips completed shards (resume).

Usage (GPU, via Slurm):  python scripts/extract_pose_phoenix.py --split train --out DIR
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from slp.data.phoenix import find_root, load_split
from slp.utils.experiment import SCRATCH_ROOT
from slp.pose.openpose import OpenPoseExtractor
from slp.utils.experiment import StopFlag, hardware_info, now, write_json


def _identity(x):
    return x


class Frames(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        fr = s.frames()
        imgs = np.stack([cv2.imread(str(p), cv2.IMREAD_COLOR) for p in fr]) if fr else np.zeros((0, 260, 210, 3), np.uint8)
        return s.name, imgs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(SCRATCH_ROOT / "data/phoenix14t"))
    ap.add_argument("--weights", default=str(SCRATCH_ROOT / "models/openpose/body_pose_model.pth"))
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard-size", type=int, default=250)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N samples")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--no-half", action="store_true")
    a = ap.parse_args()

    root = find_root(Path(a.base))
    samples = load_split(root, a.split)
    if a.limit:
        samples = samples[: a.limit]
    out = Path(a.out) / a.split
    out.mkdir(parents=True, exist_ok=True)
    ext = OpenPoseExtractor(a.weights, half=not a.no_half)
    stop = StopFlag()
    shards = [samples[i:i + a.shard_size] for i in range(0, len(samples), a.shard_size)]
    t_start = time.time(); n_frames = 0
    for k, shard in enumerate(shards):
        f = out / f"shard_{k:04d}.npz"
        if f.exists():
            continue
        res = {}
        dl = DataLoader(Frames(shard), batch_size=None, collate_fn=_identity, num_workers=a.workers,
                        prefetch_factor=4 if a.workers else None)
        for name, imgs in dl:
            kp = []
            for i in range(0, len(imgs), a.batch):
                kp.append(ext(imgs[i:i + a.batch]))
            res[name] = (np.concatenate(kp) if kp else np.zeros((0, 18, 3), np.float32)).astype(np.float16)
            n_frames += len(imgs)
            if stop.stop:
                break
        if stop.stop:
            print("[signal] stopping before shard completion; rerun to resume", flush=True)
            raise SystemExit(3)
        tmp = f.with_name(f.stem + ".tmp.npz")   # np.savez keeps a trailing .npz suffix
        np.savez_compressed(tmp, **res)
        tmp.replace(f)
        el = time.time() - t_start
        print(f"[shard {k + 1}/{len(shards)}] frames so far {n_frames} ({n_frames / el:.1f} fps)", flush=True)
    write_json(out / "manifest.json", {"split": a.split, "n_samples": len(samples), "n_shards": len(shards),
                                       "weights": a.weights, "model": "openpose_coco18_body",
                                       "decoding": "single-person heatmap argmax, gaussian sigma=3, thr=0.1",
                                       "boxsize": ext.boxsize, "scale": ext.scale, "half": ext.half,
                                       "finished": now(), "hardware": hardware_info()})


if __name__ == "__main__":
    main()
