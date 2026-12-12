#!/usr/bin/env python
"""Build the gloss -> mean-skeleton lookup table from PHOENIX14T train poses (CPU).

  python scripts/build_lut.py --out LUT.pkl [--segment uniform|dtw_refine] [--reference first|medoid]
         [--norm-mode frame|sequence]

Also evaluates the LUT on dev (or --eval-split) with the supplementary pose
metric: DTW-aligned mean joint error (in reference-skeleton pixels) between the
LUT sequence for the GT glosses and the normalised GT OpenPose sequence.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from slp.data.phoenix import find_root, load_split
from slp.utils.experiment import SCRATCH_ROOT
from slp.pose.dtw import dtw_path, frame_cost
from slp.pose.joints import COCO18_TO_OURS
from slp.pose.lut import GlossLUT
from slp.pose.normalize import interpolate_missing, normalise_sequence
from slp.utils.experiment import append_registry, now, source_hash, write_json


def load_pose(pose_dir: Path, split: str) -> dict:
    out = {}
    for f in sorted((pose_dir / split).glob("shard_*.npz")):
        if ".tmp" in f.name:
            continue
        z = np.load(f)
        out.update({k: z[k].astype(np.float32) for k in z.files})
    return out


def prepare(kp18: np.ndarray, ref: np.ndarray, mode: str, max_gap: int) -> np.ndarray:
    k = kp18[:, COCO18_TO_OURS, :2].copy()
    k = interpolate_missing(k, max_gap=max_gap)
    return normalise_sequence(k, ref, mode)


def reference_skeleton(pose: dict, samples, signer: str) -> np.ndarray:
    """Median skeleton of one signer over all their train frames (C)."""
    arr = [pose[s.name][:, COCO18_TO_OURS, :2] for s in samples if s.speaker == signer and s.name in pose]
    return np.nanmedian(np.concatenate(arr), axis=0).astype(np.float32)


def eval_lut(lut: GlossLUT, seqs, glosses, blend: int = 0) -> dict:
    errs, n_empty = [], 0
    for gt, gl in zip(seqs, glosses):
        pred, _ = lut.sequence_for(gl, blend=blend)
        if len(pred) == 0 or not np.isfinite(gt).any():
            n_empty += 1; continue
        d, path = dtw_path(frame_cost(pred, gt))
        e = [np.nanmean(np.linalg.norm(pred[i] - gt[j], axis=-1)) for i, j in path]
        errs.append(float(np.nanmean(e)))
    return {"dtw_mje_px": float(np.mean(errs)), "dtw_mje_px_median": float(np.median(errs)),
            "n_eval": len(errs), "n_empty": n_empty}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(SCRATCH_ROOT / "data/phoenix14t"))
    ap.add_argument("--pose", default=str(SCRATCH_ROOT / "data/phoenix14t/pose_openpose_coco18"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--segment", default="uniform")
    ap.add_argument("--reference", default="first")
    ap.add_argument("--norm-mode", default="frame")
    ap.add_argument("--max-gap", type=int, default=5)
    ap.add_argument("--max-examples", type=int, default=200)
    ap.add_argument("--refine-iters", type=int, default=2)
    ap.add_argument("--blend", type=int, default=0)
    ap.add_argument("--ref-signer", default="auto")
    ap.add_argument("--eval-split", default="dev")
    ap.add_argument("--train-split", default="train", help="split to build the LUT from (smoke tests only: dev)")
    ap.add_argument("--train-gloss-source", choices=("simple", "complex"), default="simple",
                    help="training gloss annotation protocol; dev evaluation always uses official split annotations")
    ap.add_argument("--hypothesis", default="")
    a = ap.parse_args()
    t0 = time.time()
    root = find_root(Path(a.base))
    tr = load_split(root, a.train_split)
    pose_tr = load_pose(Path(a.pose), a.train_split)

    # Resolve training glosses by sample ID, never by assuming CSV/NSLT row order.
    if a.train_gloss_source == "simple":
        gloss_by_name = {s.name: s.glosses for s in tr}
    else:
        if a.train_split != "train":
            raise ValueError("Complex annotation source is supported only for the train split.")
        complex_csv = root / "annotations" / "manual" / "PHOENIX-2014-T.train-complex-annotation.corpus.csv"
        if not complex_csv.is_file():
            raise FileNotFoundError(f"Complex training annotation not found: {complex_csv}")
        gloss_by_name = {}
        with complex_csv.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="|")
            if not reader.fieldnames or not {"name", "orth"}.issubset(reader.fieldnames):
                raise ValueError(f"Unexpected complex annotation columns: {reader.fieldnames}")
            for row in reader:
                name = row["name"].strip()
                if not name or name in gloss_by_name:
                    raise ValueError(f"Empty or duplicate sample ID in complex annotation: {name!r}")
                gloss_by_name[name] = row["orth"].strip().split()

    sample_names = {s.name for s in tr}
    if len(sample_names) != len(tr):
        raise ValueError("Duplicate sample IDs in loaded training split.")
    missing_gloss = sample_names - set(gloss_by_name)
    extra_gloss = set(gloss_by_name) - sample_names
    if missing_gloss or extra_gloss:
        raise ValueError(
            f"Training gloss/sample ID mismatch: missing={len(missing_gloss)}, "
            f"extra={len(extra_gloss)}"
        )
    missing_pose = sample_names - set(pose_tr)
    extra_pose = set(pose_tr) - sample_names
    if missing_pose or extra_pose:
        raise ValueError(
            f"Training pose/sample ID mismatch: missing={len(missing_pose)}, "
            f"extra={len(extra_pose)}"
        )
    if any(not gloss_by_name[s.name] for s in tr):
        raise ValueError("At least one training sample has an empty gloss sequence.")

    if a.ref_signer == "auto":
        from collections import Counter
        a.ref_signer = Counter(s.speaker for s in tr).most_common(1)[0][0]
    ref = reference_skeleton(pose_tr, tr, a.ref_signer)
    seqs, gls = [], []
    for s in tr:
        seqs.append(prepare(pose_tr[s.name], ref, a.norm_mode, a.max_gap))
        gls.append(gloss_by_name[s.name])
    lut = GlossLUT.build(seqs, gls, segment=a.segment, reference=a.reference,
                         max_examples=a.max_examples, refine_iters=a.refine_iters)
    lut.meta.update({"ref_signer": a.ref_signer, "ref_skeleton": ref, "norm_mode": a.norm_mode,
                     "max_gap": a.max_gap, "blend": a.blend, "train_gloss_source": a.train_gloss_source})
    lut.meta.pop("segments", None)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    lut.save(a.out)
    ev = load_split(root, a.eval_split)
    pose_ev = load_pose(Path(a.pose), a.eval_split)
    eseqs, egls = [], []
    eval_names = {s.name for s in ev}
    if len(eval_names) != len(ev):
        raise ValueError("Duplicate sample IDs in evaluation split.")
    missing_eval_pose = eval_names - set(pose_ev)
    if missing_eval_pose:
        raise ValueError(f"Evaluation split has {len(missing_eval_pose)} samples without pose sequences.")
    for s in ev:
        eseqs.append(prepare(pose_ev[s.name], ref, a.norm_mode, a.max_gap))
        egls.append(s.glosses)
    m = eval_lut(lut, eseqs, egls, a.blend)
    # trivial reference points: a single static mean pose of the reference signer
    static = GlossLUT({g: ref[None].repeat(10, 0) for g in lut.templates}, {}, {})
    m_static = eval_lut(static, eseqs, egls)
    res = {"exp_id": a.exp_id, "kind": "pose_lut", "hypothesis": a.hypothesis, "args": vars(a),
           "n_templates": len(lut.templates), "eval_split": a.eval_split, "metrics": m,
           "static_pose_baseline": m_static, "lut_path": a.out, "time": now(),
           "runtime_s": time.time() - t0, "source_hash": source_hash()}
    write_json(Path(a.out).with_suffix(".eval.json"), res)
    append_registry(res)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
