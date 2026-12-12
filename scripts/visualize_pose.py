#!/usr/bin/env python
"""Pose-stage visualisations (CPU):
  1. raw OpenPose skeletons over frames          (raw_<name>.jpg)
  2. normalised skeletons (Eq. 3-5)              (norm_<name>.jpg)
  3. individual example sequences of one gloss   (gloss_<G>_examples.png)
  4. the same examples after DTW warping          (gloss_<G>_dtw.png)
  5. the mean template (Eq. 6)                    (gloss_<G>_template.png)
  6. a predicted full sentence pose sequence      (pred_<name>.jpg)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from slp.data.phoenix import find_root, load_split
from slp.utils.experiment import SCRATCH_ROOT
from slp.pose.dtw import warp_to_reference
from slp.pose.joints import BONES, COCO18_TO_OURS, J
from slp.pose.lut import GlossLUT, uniform_segments
from slp.pose.normalize import interpolate_missing, normalise_sequence

import sys
sys.path.insert(0, str(Path(__file__).parent))
from build_lut import load_pose  # noqa: E402


def overlay(img, xy, color=(0, 0, 255)):
    img = img.copy()
    for a, b in BONES:
        if np.isfinite(xy[[a, b]]).all():
            cv2.line(img, tuple(int(v) for v in xy[a]), tuple(int(v) for v in xy[b]), color, 2)
    for p in xy:
        if np.isfinite(p).all():
            cv2.circle(img, (int(p[0]), int(p[1])), 3, (0, 255, 0), -1)
    return img


def skel_canvas(xy, w=210, h=260):
    return overlay(np.full((h, w, 3), 255, np.uint8), xy)


def strip(imgs, n=10):
    idx = np.linspace(0, len(imgs) - 1, min(n, len(imgs))).astype(int)
    return np.concatenate([imgs[i] for i in idx], 1)


def plot_traj(seqs, title, path, joint="r_wrist"):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    for s in seqs:
        ax[0].plot(s[:, J[joint], 0], alpha=0.5); ax[1].plot(s[:, J[joint], 1], alpha=0.5)
    ax[0].set_title(f"{joint} x"); ax[1].set_title(f"{joint} y"); fig.suptitle(title)
    for a in ax: a.set_xlabel("frame")
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(SCRATCH_ROOT / "data/phoenix14t"))
    ap.add_argument("--pose", default=str(SCRATCH_ROOT / "data/phoenix14t/pose_openpose_coco18"))
    ap.add_argument("--lut", required=True)
    ap.add_argument("--gloss", default="REGEN")
    ap.add_argument("--n-seq", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    root = find_root(Path(a.base))
    lut = GlossLUT.load(a.lut)
    ref, mode = lut.meta["ref_skeleton"], lut.meta.get("norm_mode", "frame")
    dev = load_split(root, "dev")[: a.n_seq]
    pose = load_pose(Path(a.pose), "dev")
    for s in dev:
        frames = [cv2.imread(str(p)) for p in s.frames()]
        kp = pose[s.name][:, COCO18_TO_OURS, :2]
        cv2.imwrite(str(out / f"raw_{s.name}.jpg"), strip([overlay(f, k) for f, k in zip(frames, kp)]))
        nk = normalise_sequence(interpolate_missing(kp, 5), ref, mode)
        cv2.imwrite(str(out / f"norm_{s.name}.jpg"), strip([skel_canvas(k) for k in nk]))
        pred, spans = lut.sequence_for(s.glosses)
        if len(pred):
            cv2.imwrite(str(out / f"pred_{s.name}.jpg"), strip([skel_canvas(k) for k in pred], 12))
    # one gloss: examples, DTW warped, template (train, uniform segmentation)
    tr = load_split(root, "train")
    pose_tr = load_pose(Path(a.pose), "train")
    ex = []
    for s in tr:
        if a.gloss in s.glosses and s.name in pose_tr:
            nk = normalise_sequence(interpolate_missing(pose_tr[s.name][:, COCO18_TO_OURS, :2], 5), ref, mode)
            for g, (b, e) in zip(s.glosses, uniform_segments(len(nk), len(s.glosses))):
                if g == a.gloss:
                    ex.append(nk[b:e])
        if len(ex) >= 12:
            break
    if ex:
        plot_traj(ex, f"{a.gloss}: {len(ex)} raw examples (uniform segments)", out / f"gloss_{a.gloss}_examples.png")
        warped = [warp_to_reference(e, ex[0])[0] for e in ex]
        plot_traj(warped, f"{a.gloss}: DTW-warped to example 0", out / f"gloss_{a.gloss}_dtw.png")
        tpl = lut.templates.get(a.gloss)
        if tpl is not None:
            plot_traj([tpl], f"{a.gloss}: LUT template", out / f"gloss_{a.gloss}_template.png")
            cv2.imwrite(str(out / f"gloss_{a.gloss}_template_frames.jpg"), strip([skel_canvas(k) for k in tpl]))
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
