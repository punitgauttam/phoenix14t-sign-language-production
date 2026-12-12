#!/usr/bin/env python
"""Downstream effect of Text2Gloss quality on pose production (CPU, read-only on LUT and data).

For each gloss source (GT references and any number of hypothesis files, all in NSLT line order), map glosses
through an existing LUT and compute the supplementary DTW-MJE (reference-skeleton pixels) against the
normalised GT OpenPose sequence of the same video. GT glosses -> LUT reproduces the number in the LUT's
.eval.json, which is checked.

  python scripts/eval_text2pose.py --lut S/experiments/pose/LUT-B0-uniform.pkl --split dev \
      --hyp B0=S/.../T2G-B0-paper-s285/best_dev.hyp --hyp R1=... --out reports/data/text2pose_dev.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from slp.pose.lut import GlossLUT
from slp.text2gloss.data import read_lines
from slp.utils.experiment import SCRATCH_ROOT, now, source_hash, write_json

sys.path.insert(0, str(Path(__file__).parent))
from build_lut import eval_lut, load_pose, prepare  # noqa: E402

NSLT = Path(__file__).resolve().parents[1] / "third_party/nslt/Data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lut", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--hyp", action="append", default=[], help="NAME=path (NSLT line order)")
    ap.add_argument("--pose", default=str(SCRATCH_ROOT / "data/phoenix14t/pose_openpose_coco18"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lut = GlossLUT.load(a.lut)
    m = lut.meta
    names = [Path(l.strip().rstrip("/")).name for l in read_lines(NSLT / f"phoenix2014T.{a.split}.sign")]
    refs = read_lines(NSLT / f"phoenix2014T.{a.split}.gloss")
    pose = load_pose(Path(a.pose), a.split)
    keep = [i for i, n in enumerate(names) if n in pose]
    seqs = [prepare(pose[names[i]], m["ref_skeleton"], m["norm_mode"], m["max_gap"]) for i in keep]
    sources = {"GT_gloss": refs} | {kv.split("=", 1)[0]: read_lines(kv.split("=", 1)[1]) for kv in a.hyp}
    res = {"lut": a.lut, "split": a.split, "n_videos": len(keep), "time": now(), "source_hash": source_hash(),
           "metric": "DTW-MJE px (lower is better); supplementary, not in the paper", "results": {}}
    for name, lines in sources.items():
        assert len(lines) == len(names), f"{name}: {len(lines)} lines vs {len(names)}"
        gls = [lines[i].split() for i in keep]
        oov = sum(g not in lut.templates for s in gls for g in s) / max(1, sum(len(s) for s in gls))
        r = eval_lut(lut, seqs, gls, m.get("blend", 0))
        r["gloss_oov_rate_vs_lut"] = oov
        res["results"][name] = r
        print(f"{name:>12}: DTW-MJE {r['dtw_mje_px']:.4f} (median {r['dtw_mje_px_median']:.4f}) "
              f"n={r['n_eval']} empty={r['n_empty']} lut-oov={oov:.3f}", flush=True)
    ev = Path(a.lut).with_suffix(".eval.json")
    if ev.exists() and a.split == json.loads(ev.read_text(encoding="utf-8"))["eval_split"]:
        ref = json.loads(ev.read_text(encoding="utf-8"))["metrics"]["dtw_mje_px"]
        res["gt_matches_lut_eval_json"] = abs(ref - res["results"]["GT_gloss"]["dtw_mje_px"]) < 1e-6
        print("GT reproduces LUT eval.json:", res["gt_matches_lut_eval_json"], ref)
    write_json(Path(a.out), res)


if __name__ == "__main__":
    main()
