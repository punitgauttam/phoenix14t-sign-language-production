#!/usr/bin/env python
"""Build the 128x128 frame cache + keypoint index for the generation network (CPU job).

Requires pose shards from scripts/extract_pose_phoenix.py.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from slp.data.phoenix import find_root, load_split
from slp.utils.experiment import SCRATCH_ROOT
from slp.generation.data import SIZE, choose_base_frames, keypoints_to_128, square_resize


def load_pose(pose_dir: Path, split: str) -> dict:
    out = {}
    for f in sorted((pose_dir / split).glob("shard_*.npz")):
        if ".tmp" in f.name:
            continue
        z = np.load(f)
        out.update({k: z[k] for k in z.files})
    return out


def _read(args):
    paths = args
    return np.stack([square_resize(cv2.imread(str(p), cv2.IMREAD_COLOR)) for p in paths])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(SCRATCH_ROOT / "data/phoenix14t"))
    ap.add_argument("--pose", default=str(SCRATCH_ROOT / "data/phoenix14t/pose_openpose_coco18"))
    ap.add_argument("--out", default=str(SCRATCH_ROOT / "data/phoenix14t/frame_cache128_s4"))
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    ap.add_argument("--dense-eval", action="store_true", help="stride 1 for dev/test")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    root = find_root(Path(a.base))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    plan = []   # (split, name, signer, frame_idx, path, kp10)
    for sp in a.splits:
        pose = load_pose(Path(a.pose), sp)
        st = 1 if (a.dense_eval and sp != "train") else a.stride
        for s in load_split(root, sp):
            fr = s.frames()
            if s.name not in pose or len(fr) != len(pose[s.name]):
                print(f"[warn] pose/frames mismatch {sp}/{s.name}"); continue
            kp = keypoints_to_128(pose[s.name].astype(np.float32))
            for t in range(0, len(fr), st):
                plan.append((sp, s.name, s.speaker, t, fr[t], kp[t]))
    n = len(plan)
    print(f"caching {n} frames")
    mm = np.memmap(out / "frames.u8", np.uint8, "w+", shape=(n, SIZE, SIZE, 3))
    chunk = 512
    jobs = [[p[4] for p in plan[i:i + chunk]] for i in range(0, n, chunk)]
    with ProcessPoolExecutor(a.workers) as ex:
        for ci, arr in enumerate(ex.map(_read, jobs)):
            mm[ci * chunk: ci * chunk + len(arr)] = arr
            if ci % 50 == 0:
                print(f"  {ci * chunk}/{n}", flush=True)
    mm.flush()
    index = {"split": np.array([p[0] for p in plan]), "name": np.array([p[1] for p in plan]),
             "signer": np.array([p[2] for p in plan]), "t": np.array([p[3] for p in plan], np.int32),
             "kp": np.stack([p[5] for p in plan]).astype(np.float32)}
    np.savez(out / "index.npz", **index)
    base = choose_base_frames(index, "train" if "train" in a.splits else a.splits[0])
    (out / "base_frames.json").write_text(json.dumps(base, indent=1), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({"n": n, "size": SIZE, "stride": a.stride, "splits": a.splits,
                                               "dense_eval": a.dense_eval, "pose": a.pose}, indent=1), encoding="utf-8")
    print("done", n, base)


if __name__ == "__main__":
    main()
