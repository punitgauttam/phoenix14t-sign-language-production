#!/usr/bin/env python
"""PHOENIX14T integrity, statistics and split-leakage checks.

Checks:
  * annotation CSVs parse; sample counts per split; signer counts
  * every sample has a frame directory with >=1 frame; frame size 210x260
  * vocab sizes (gloss / German) per split, OOV rates of dev/test vs train
  * leakage: duplicate sample names across splits; identical (text, gloss)
    pairs shared between train and dev/test (reported, not removed -- the
    official split is used as released)
  * NSLT text files (used for Text2Gloss) == official CSV columns, line by line
Writes a JSON report.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from slp.data.phoenix import SPLITS, find_root, load_split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/scratch/punit.kumar.pg26/stoll-bmvc2018/data/phoenix14t")
    ap.add_argument("--nslt", default="/scratch/punit.kumar.pg26/stoll-bmvc2018/data/phoenix14t/nslt_text")
    ap.add_argument("--sign-dir", default="/home/punit.kumar.pg26/projects/stoll-bmvc2018-sign-language-production/third_party/nslt/Data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frame-check", type=int, default=200, help="samples per split to open frames")
    a = ap.parse_args()
    root = find_root(Path(a.base))
    rep = {"root": str(root), "splits": {}}
    data = {s: load_split(root, s) for s in SPLITS}
    train_g = Counter(g for x in data["train"] for g in x.glosses)
    train_w = Counter(w for x in data["train"] for w in x.translation.split())
    for s, xs in data.items():
        gl = Counter(g for x in xs for g in x.glosses)
        ww = Counter(w for x in xs for w in x.translation.split())
        missing_dirs = [x.name for x in xs if not x.frame_dir.is_dir()]
        nfr = []
        rng = random.Random(0)
        sizes = Counter()
        for x in rng.sample(xs, min(a.frame_check, len(xs))):
            fr = x.frames()
            nfr.append(len(fr))
            if fr:
                from PIL import Image
                with Image.open(fr[0]) as im:
                    sizes[f"{im.size[0]}x{im.size[1]}"] += 1
        rep["splits"][s] = {
            "n_samples": len(xs), "n_signers": len({x.speaker for x in xs}),
            "signers": dict(Counter(x.speaker for x in xs)),
            "gloss_vocab": len(gl), "german_vocab": len(ww),
            "gloss_tokens": sum(gl.values()), "german_tokens": sum(ww.values()),
            "gloss_oov_types_vs_train": len(set(gl) - set(train_g)) if s != "train" else 0,
            "gloss_oov_token_rate_vs_train": (sum(c for g, c in gl.items() if g not in train_g) / sum(gl.values())) if s != "train" else 0.0,
            "german_oov_token_rate_vs_train": (sum(c for w, c in ww.items() if w not in train_w) / sum(ww.values())) if s != "train" else 0.0,
            "missing_frame_dirs": len(missing_dirs), "missing_examples": missing_dirs[:5],
            "frames_checked": len(nfr), "frames_mean": (sum(nfr) / len(nfr)) if nfr else None,
            "frames_min": min(nfr) if nfr else None, "frames_max": max(nfr) if nfr else None,
            "frame_sizes": dict(sizes),
        }
    names = {s: {x.name for x in xs} for s, xs in data.items()}
    rep["leakage"] = {
        "name_overlap": {f"{a_}-{b_}": len(names[a_] & names[b_]) for a_, b_ in [("train", "dev"), ("train", "test"), ("dev", "test")]},
        "identical_pairs_train_dev": len({(x.translation, x.orth) for x in data["train"]} & {(x.translation, x.orth) for x in data["dev"]}),
        "identical_pairs_train_test": len({(x.translation, x.orth) for x in data["train"]} & {(x.translation, x.orth) for x in data["test"]}),
        "identical_text_train_test": len({x.translation for x in data["train"]} & {x.translation for x in data["test"]}),
    }
    # NSLT text files vs official CSV (NSLT order differs: align by sample name from the .sign files)
    cmp = {}
    import re as _re
    cx = {r.name: r.orth for r in load_split(root, "train")}
    try:
        import csv as _csv
        with open(root / "annotations" / "manual" / "PHOENIX-2014-T.train-complex-annotation.corpus.csv", encoding="utf-8") as fh:
            cx = {r["name"]: r["orth"].strip() for r in _csv.DictReader(fh, delimiter="|")}
    except FileNotFoundError:
        cx = {}
    for s in SPLITS:
        de = Path(a.nslt, f"phoenix2014T.{s}.de").read_text(encoding="utf-8").splitlines()
        gl = Path(a.nslt, f"phoenix2014T.{s}.gloss").read_text(encoding="utf-8").splitlines()
        names = [l.strip().rstrip("/").split("/")[-1] for l in Path(a.sign_dir, f"phoenix2014T.{s}.sign").read_text().splitlines()]
        by = {x.name: x for x in data[s]}
        cmp[s] = {"n_nslt": len(de), "n_csv": len(data[s]), "names_missing_in_csv": sum(n not in by for n in names),
                  "same_order_as_csv": names == [x.name for x in data[s]],
                  "de_equal_after_strip_final_period": sum(_re.sub(r" \.$", "", d) == by[n].translation for n, d in zip(names, de)),
                  "gloss_equal_official": sum(g == by[n].orth for n, g in zip(names, gl)),
                  "gloss_equal_complex_annotation": sum(g == cx.get(n) for n, g in zip(names, gl)) if s == "train" else None}
    rep["nslt_vs_official"] = cmp
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=1, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main()
