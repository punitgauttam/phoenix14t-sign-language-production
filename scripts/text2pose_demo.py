#!/usr/bin/env python
"""End-to-end Text -> Gloss -> Skeletal-pose demo (no GAN).

German sentence --Text2Gloss checkpoint (beam search)--> gloss sequence
                --gloss->pose LUT (Eq. 3-6 templates)--> normalised 10-joint skeleton sequence

Two input modes:
  --split dev --n 5 [--names N1 N2]   PHOENIX14T sentences (line order from NSLT *.sign files);
                                      also renders the GT skeleton and LUT(GT glosses) for comparison
                                      and reports the supplementary DTW-MJE.
  --sentences "am tag regen ." ...    free text (lower-cased, tokenised on spaces, as in training data)

Per example writes: <id>.json (text, ref/hyp glosses, unknown glosses, spans, metrics),
<id>_pose.npy (hyp LUT sequence, [T,10,2] reference-skeleton pixels), <id>_strip.jpg
(rows: GT pose | LUT(GT gloss) | LUT(hyp gloss)), <id>.mp4 (animated hyp skeleton with captions).
Runs on CPU (decoding a handful of sentences takes seconds) or GPU.
Use --split test only for the final selected model (no test-set model selection).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from slp.pose.dtw import dtw_path, frame_cost
from slp.pose.joints import COCO18_TO_OURS
from slp.pose.lut import GlossLUT
from slp.pose.normalize import interpolate_missing, normalise_sequence
from slp.text2gloss.beam import translate_corpus
from slp.text2gloss.data import encode_sources, read_lines
from slp.text2gloss.model import AttnSeq2Seq
from slp.text2gloss.train import build
from slp.utils.experiment import SCRATCH_ROOT, load_config, now, source_hash, write_json

sys.path.insert(0, str(Path(__file__).parent))
from build_lut import load_pose  # noqa: E402
from visualize_pose import skel_canvas, strip  # noqa: E402


def caption(img, lines):
    img = img.copy()
    for i, l in enumerate(lines):
        cv2.putText(img, l[:60], (4, 14 + 14 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def write_mp4(path: Path, seq: np.ndarray, spans, text: str, fps: int = 25) -> None:
    w, h = 210, 260
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for t, k in enumerate(seq):
        g = next((s[0] for s in spans if s[1] <= t < s[2]), "")
        vw.write(caption(skel_canvas(k, w, h), [text[:34], f"gloss: {g}"]))
    vw.release()


def dtw_mje(pred, gt) -> float | None:
    if len(pred) == 0 or not np.isfinite(gt).any():
        return None
    _, path = dtw_path(frame_cost(pred, gt))
    return float(np.nanmean([np.nanmean(np.linalg.norm(pred[i] - gt[j], axis=-1)) for i, j in path]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t2g-config", required=True)
    ap.add_argument("--t2g-exp", required=True, help="experiment id under experiments/text2gloss")
    ap.add_argument("--checkpoint", default=None, help="default: <exp>/best.pt (selected on dev)")
    ap.add_argument("--lut", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--sentences", nargs="*", default=None)
    ap.add_argument("--nslt-dir", default=str(Path(__file__).resolve().parents[1] / "third_party/nslt/Data"))
    ap.add_argument("--pose", default=str(SCRATCH_ROOT / "data/phoenix14t/pose_openpose_coco18"))
    ap.add_argument("--blend", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    cfg = load_config(a.t2g_config, [])
    sv, tv, mcfg = build(cfg)
    model = AttnSeq2Seq(mcfg).to(a.device).eval()
    ck_path = Path(a.checkpoint or SCRATCH_ROOT / "experiments/text2gloss" / a.t2g_exp / "best.pt")
    ck = torch.load(ck_path, map_location=a.device, weights_only=False)
    model.load_state_dict(ck["model"])
    lut = GlossLUT.load(a.lut)
    ref, mode, gap = lut.meta["ref_skeleton"], lut.meta.get("norm_mode", "frame"), lut.meta.get("max_gap", 5)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    items = []   # (id, text, ref_gloss or None, gt_pose or None)
    if a.sentences:
        items = [(f"free{i:02d}", s.strip().lower(), None, None) for i, s in enumerate(a.sentences)]
    else:
        d = cfg["data"]
        src, tgt = read_lines(d[f"{a.split}_src"]), read_lines(d[f"{a.split}_tgt"])
        names = [Path(l.strip().rstrip("/")).name for l in read_lines(f"{a.nslt_dir}/phoenix2014T.{a.split}.sign")]
        assert len(names) == len(src) == len(tgt), "NSLT .sign/.de/.gloss not line-aligned"
        sel = [names.index(n) for n in a.names] if a.names else list(range(min(a.n, len(names))))
        pose = load_pose(Path(a.pose), a.split)
        for i in sel:
            gt = None
            if names[i] in pose:
                gt = normalise_sequence(interpolate_missing(pose[names[i]][:, COCO18_TO_OURS, :2], gap), ref, mode)
            items.append((names[i], src[i].strip(), tgt[i].strip(), gt))

    with torch.no_grad():
        outs = translate_corpus(model, encode_sources([it[1] for it in items], sv,
                                                      source_reverse=cfg["data"].get("source_reverse", False)),
                                tv.sos_id, tv.eos_id, beam_width=cfg["eval"]["beam_width"],
                                length_penalty_weight=cfg["eval"].get("length_penalty_weight", 0.0))
    summary = []
    for (iid, text, refg, gt), o in zip(items, outs):
        hyp = tv.decode(o)
        seq, spans = lut.sequence_for(hyp, blend=a.blend)
        rec = {"id": iid, "text": text, "hyp_gloss": " ".join(hyp), "ref_gloss": refg,
               "unknown_hyp_glosses": [g for g in hyp if g not in lut.templates],
               "spans": [list(s) for s in spans], "n_frames": int(len(seq))}
        rows = []
        if gt is not None:
            rows.append(caption(strip([skel_canvas(k) for k in gt], 10), ["GT OpenPose (normalised)"]))
            seq_ref, _ = lut.sequence_for(refg.split(), blend=a.blend)
            rec["dtw_mje_px_hyp_vs_gt"] = dtw_mje(seq, gt)
            rec["dtw_mje_px_refgloss_vs_gt"] = dtw_mje(seq_ref, gt)
            if len(seq_ref):
                rows.append(caption(strip([skel_canvas(k) for k in seq_ref], 10), ["LUT(GT gloss): " + refg]))
        if len(seq):
            rows.append(caption(strip([skel_canvas(k) for k in seq], 10), ["LUT(predicted gloss): " + rec["hyp_gloss"]]))
            np.save(out / f"{iid}_pose.npy", seq.astype(np.float32))
            write_mp4(out / f"{iid}.mp4", seq, spans, text)
        if rows:
            wmax = max(r.shape[1] for r in rows)
            rows = [np.pad(r, ((0, 0), (0, wmax - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
            cv2.imwrite(str(out / f"{iid}_strip.jpg"), np.concatenate(rows, 0))
        write_json(out / f"{iid}.json", rec)
        summary.append(rec)
        print(json.dumps({k: rec[k] for k in ("id", "text", "ref_gloss", "hyp_gloss", "n_frames")}, ensure_ascii=False))
    write_json(out / "summary.json", {"t2g_exp": a.t2g_exp, "checkpoint": str(ck_path),
                                      "checkpoint_step": ck.get("state", {}).get("step"),
                                      "lut": a.lut, "split": None if a.sentences else a.split,
                                      "time": now(), "source_hash": source_hash(), "examples": summary})


if __name__ == "__main__":
    main()
