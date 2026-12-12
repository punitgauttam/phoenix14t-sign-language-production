#!/usr/bin/env python
"""Qualitative pathways of the paper's Table 3 for a few dev/test sentences (GPU).

  GAN       : GT OpenPose skeleton of the sentence (normalised to the reference
              skeleton, mapped onto the target signer's base skeleton) -> generator
  LUT+GAN   : GT glosses -> lookup table -> generator
  FULL      : German text -> Text2Gloss predictions (hyp file) -> LUT -> generator
Writes per-sentence MP4s and a contact sheet (every 10th frame, like Table 3)
with GT frames on top.  Also writes the skeleton-only renderings.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from slp.data.phoenix import find_root, load_split
from slp.utils.experiment import SCRATCH_ROOT
from slp.generation.data import SIZE, FrameCache, raw_xy_to_128, square_resize, to_tensor
from slp.generation.networks import EncoderGenerator
from slp.pose.heatmap import binary_heatmap
from slp.pose.joints import BONES, COCO18_TO_OURS, NECK
from slp.pose.lut import GlossLUT
from slp.pose.normalize import denormalise, interpolate_missing, normalise_sequence


def load_pose(pose_dir: Path, split: str, names) -> dict:
    out = {}
    for f in sorted((pose_dir / split).glob("shard_*.npz")):
        z = np.load(f)
        for k in z.files:
            if k in names:
                out[k] = z[k].astype(np.float32)
    return out


def draw_skel(xy: np.ndarray, size: int = SIZE) -> np.ndarray:
    img = np.full((size, size, 3), 255, np.uint8)
    for a, b in BONES:
        if np.isfinite(xy[[a, b]]).all():
            cv2.line(img, tuple(int(v) for v in xy[a]), tuple(int(v) for v in xy[b]), (40, 40, 200), 2)
    for p in xy:
        if np.isfinite(p).all():
            cv2.circle(img, (int(p[0]), int(p[1])), 2, (0, 0, 0), -1)
    return img


@torch.no_grad()
def render(G, base_img: np.ndarray, seq128: np.ndarray, dev, radius: float) -> np.ndarray:
    frames = []
    bt = to_tensor(base_img)[None].to(dev)
    for i in range(0, len(seq128), 32):
        hm = torch.from_numpy(np.stack([binary_heatmap(s, SIZE, radius) for s in seq128[i:i + 32]])).float().to(dev)
        out = G(bt.expand(len(hm), -1, -1, -1), hm)
        frames.append(((out.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(frames) if frames else np.zeros((0, SIZE, SIZE, 3), np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-exp", required=True)
    ap.add_argument("--lut", required=True)
    ap.add_argument("--t2g-hyp", required=True, help="Text2Gloss hypotheses for --split (line-aligned)")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=str(SCRATCH_ROOT / "data/phoenix14t"))
    ap.add_argument("--pose", default=str(SCRATCH_ROOT / "data/phoenix14t/pose_openpose_coco18"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    exp = Path(a.gen_exp)
    meta = json.loads((exp / "meta.json").read_text(encoding="utf-8"))
    cfg = meta["config"]; signer = meta["finetune_signer"]
    radius = cfg["model"].get("heatmap_radius", 3.0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    G = EncoderGenerator(use_skips=cfg["model"].get("use_skips", True), fc1=cfg["model"].get("fc1", 8192)).to(dev).eval()
    G.load_state_dict(torch.load(exp / "G_finetune.pt", map_location=dev, weights_only=False)["G"])
    cache = FrameCache(cfg["data"]["cache"])
    base_idx = cache.base[signer]
    base_img = cache.frames[base_idx]
    base_skel = cache.index["kp"][base_idx, :, :2]          # target body in 128 coords
    lut = GlossLUT.load(a.lut)
    ref = lut.meta["ref_skeleton"]; mode = lut.meta.get("norm_mode", "frame")
    root = find_root(Path(a.base))
    samples = load_split(root, a.split)
    hyps = Path(a.t2g_hyp).read_text(encoding="utf-8").splitlines()
    assert len(hyps) == len(samples), "hyp file must be line-aligned with the split"
    pick = [i for i, s in enumerate(samples) if (a.names and s.name in a.names)]
    if not pick:
        rng = np.random.default_rng(0)
        cand = [i for i, s in enumerate(samples) if s.speaker == signer] or list(range(len(samples)))
        pick = sorted(rng.choice(cand, min(a.n, len(cand)), replace=False).tolist())
    pose = load_pose(Path(a.pose), a.split, {samples[i].name for i in pick})
    report = []
    for i in pick:
        s = samples[i]
        gt_frames = np.stack([square_resize(cv2.imread(str(p))) for p in s.frames()])
        kp = interpolate_missing(pose[s.name][:, COCO18_TO_OURS, :2], max_gap=5)
        # normalised space == raw PHOENIX pixels of the reference skeleton; map both to the
        # 128-px frame with the same affine, then re-target onto the fine-tune signer's base skeleton
        ref_128 = raw_xy_to_128(ref)
        def to_target(seq_norm):
            return denormalise(raw_xy_to_128(seq_norm), ref_128, base_skel)
        gt_norm = normalise_sequence(kp, ref, mode)
        seq_gan = to_target(gt_norm)
        seq_lut, _ = lut.sequence_for(s.glosses, blend=lut.meta.get("blend", 0))
        seq_lut = to_target(seq_lut)
        seq_full, _ = lut.sequence_for(hyps[i].split(), blend=lut.meta.get("blend", 0))
        seq_full = to_target(seq_full)
        vids = {"GT": gt_frames}
        for tag, sq in (("GAN", seq_gan), ("LUT+GAN", seq_lut), ("FULL", seq_full)):
            vids[tag] = render(G, base_img, sq, dev, radius)
            vids[tag + "_skel"] = np.stack([draw_skel(x) for x in sq]) if len(sq) else np.zeros((0, SIZE, SIZE, 3), np.uint8)
        for tag, v in vids.items():
            if len(v):
                imageio.mimsave(out / f"{s.name}_{tag.replace('+', '_')}.mp4", list(v), fps=25, macro_block_size=1)
        # contact sheet: every 10th frame (Table 3 style)
        rows = []
        for tag in ("GT", "GAN", "LUT+GAN", "FULL"):
            v = vids[tag]
            sel = v[::10][:12]
            row = np.full((SIZE, SIZE * 12, 3), 255, np.uint8)
            if len(sel):
                row[:, :SIZE * len(sel)] = np.concatenate(list(sel), 1)
            cv2.putText(row, tag, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
            rows.append(row)
        cv2.imwrite(str(out / f"{s.name}_sheet.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
        report.append({"name": s.name, "signer": s.speaker, "text": s.translation, "gloss_gt": s.orth,
                       "gloss_pred": hyps[i], "n_frames_gt": len(gt_frames), "n_frames_lut": len(seq_lut),
                       "n_frames_full": len(seq_full)})
    (out / "sequences.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
