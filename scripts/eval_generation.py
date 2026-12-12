#!/usr/bin/env python
"""Evaluate a trained generator on held-out frames of the fine-tuning signer (GPU).

Pathway "GAN" of the paper (GT skeleton -> generator), quantified with the
supplementary metrics (SSIM, PSNR, LPIPS vs GT frame; OpenPose re-detection
pose adherence).  Also evaluates the real GT frames with the same OpenPose
pipeline as an upper bound for pose adherence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from slp.generation.data import SIZE, FrameCache, PoseFrameDataset
from slp.utils.experiment import SCRATCH_ROOT
from slp.generation.networks import EncoderGenerator
from slp.evaluation.image_metrics import LPIPS, pose_adherence, ssim_psnr
from slp.pose.joints import COCO18_TO_OURS
from slp.pose.openpose import OpenPoseExtractor
from slp.utils.experiment import append_registry, hardware_info, now, source_hash, write_json


def to_u8(t: torch.Tensor) -> np.ndarray:
    return ((t.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--ckpt", default="G_finetune.pt")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--max-frames", type=int, default=2000)
    ap.add_argument("--weights", default=str(SCRATCH_ROOT / "models/openpose/body_pose_model.pth"))
    a = ap.parse_args()
    exp = Path(a.exp_dir)
    meta = json.loads((exp / "meta.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = FrameCache(cfg["data"]["cache"])
    signer = meta["finetune_signer"]
    ds = PoseFrameDataset(cache, a.split, [signer], radius=cfg["model"].get("heatmap_radius", 3.0))
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(ds), min(a.max_frames, len(ds)), replace=False))
    G = EncoderGenerator(use_skips=cfg["model"].get("use_skips", True), fc1=cfg["model"].get("fc1", 8192)).to(dev)
    G.load_state_dict(torch.load(exp / a.ckpt, map_location=dev, weights_only=False)["G"])
    G.eval()
    lp = LPIPS(dev)
    op = OpenPoseExtractor(a.weights)
    ss, ps, lps, cond_kp, gen_kp, real_kp = [], [], [], [], [], []
    B = 32
    for i in range(0, len(idx), B):
        items = [ds[int(j)] for j in idx[i:i + B]]
        base = torch.stack([x[0] for x in items]).to(dev)
        real = torch.stack([x[1] for x in items]).to(dev)
        hm = torch.stack([x[2] for x in items]).to(dev)
        ks = [x[3] for x in items]
        with torch.no_grad():
            fake = G(base, hm)
        lps.append(lp(fake, real))
        fu, ru = to_u8(fake), to_u8(real)
        for f_, r_ in zip(fu, ru):
            m = ssim_psnr(f_, r_); ss.append(m["ssim"]); ps.append(m["psnr"])
        # OpenPose expects BGR; the extractor rescales to a 368-px net input internally
        gen_kp.append(op(np.ascontiguousarray(fu[..., ::-1]))[:, COCO18_TO_OURS, :2])
        real_kp.append(op(np.ascontiguousarray(ru[..., ::-1]))[:, COCO18_TO_OURS, :2])
        cond_kp.append(cache.index["kp"][ks, :, :2])
    cond, gen, rea = np.concatenate(cond_kp), np.concatenate(gen_kp), np.concatenate(real_kp)
    res = {"exp_id": exp.name, "kind": "generation_eval", "split": a.split, "signer": signer,
           "ckpt": str(exp / a.ckpt), "n_frames": int(len(idx)),
           "ssim": float(np.mean(ss)), "psnr": float(np.mean(ps)), "lpips": float(np.mean(np.concatenate(lps))),
           "pose_adherence_generated": pose_adherence(gen, cond),
           "pose_adherence_real_frames_upper_bound": pose_adherence(rea, cond),
           "time": now(), "hardware": hardware_info(), "source_hash": source_hash()}
    write_json(exp / f"eval_{a.split}_{Path(a.ckpt).stem}.json", res)
    append_registry(res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
