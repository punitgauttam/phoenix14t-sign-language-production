#!/usr/bin/env python
"""Decode-only sweep (beam width x GNMT length penalty) for a trained Text2Gloss checkpoint on DEV.

Never decodes test (selection must be dev-only).  Writes <exp>/decode_sweep_dev.json and one .hyp per setting.

  python scripts/decode_sweep.py --exp T2G-R1-simple-b32-lr5e-4-s285 [--beams 1 3 5 10] [--lps 0 0.6 1.0]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from slp.text2gloss.model import AttnSeq2Seq
from slp.text2gloss.train import build, build_model, decode_split
from slp.utils.experiment import SCRATCH_ROOT, now, source_hash, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--beams", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--lps", type=float, nargs="+", default=[0.0, 0.6, 1.0])
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    d = SCRATCH_ROOT / "experiments" / "text2gloss" / a.exp
    cfg = json.loads((d / "meta.json").read_text(encoding="utf-8"))["config"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sv, tv, mcfg = build(cfg)
    model = build_model(mcfg).to(dev)
    ck = torch.load(d / a.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    out = {"exp_id": a.exp, "checkpoint": str(d / a.checkpoint), "ckpt_step": ck["state"]["step"],
           "split": "dev", "time": now(), "source_hash": source_hash(), "results": []}
    sd = d / "decode_sweep"; sd.mkdir(exist_ok=True)
    for bw in a.beams:
        for lp in a.lps:
            if bw == 1 and lp != a.lps[0]:
                continue   # length penalty is irrelevant for greedy
            cfg["eval"]["beam_width"] = bw; cfg["eval"]["length_penalty_weight"] = lp
            t = time.time()
            r = decode_split(model, cfg, sv, tv, "dev", dev)
            (sd / f"dev_bw{bw}_lp{lp}.hyp").write_text("\n".join(r["hyps"]) + "\n", encoding="utf-8")
            m = r["metrics"]
            out["results"].append({"beam_width": bw, "length_penalty": lp, "metrics": m, "sec": time.time() - t})
            print(f"bw {bw:2d} lp {lp:.1f}: BLEU-4 {m['bleu4']:.2f} B1 {m['bleu1']:.2f} ROUGE {m['rougeL_tfnmt']:.2f} "
                  f"len {m['len_ratio']:.3f} ({time.time()-t:.0f}s)", flush=True)
            write_json(d / "decode_sweep_dev.json", out)


if __name__ == "__main__":
    main()
