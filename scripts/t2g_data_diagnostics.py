#!/usr/bin/env python
"""Text2Gloss data diagnostics (CPU, seconds).  Read-only on the data.

Compares the NSLT text files with the official-annotation files: line alignment,
annotation-style mismatch, lengths, special tokens, vocabulary/OOV coverage,
duplicates and train->dev/test leakage.

  python scripts/t2g_data_diagnostics.py --out reports/data/t2g_data_diagnostics.json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
from collections import Counter
import os
from pathlib import Path

BASE = Path(os.environ.get("SLP_SCRATCH", Path(__file__).resolve().parents[1] / "scratch")) / "data/phoenix14t"
SPLITS = ("train", "dev", "test")


def lines(p):
    return [l.rstrip("\n") for l in open(p, encoding="utf-8")]


def toks(l):
    return [t for t in l.strip().split(" ") if t]


def special(t):
    return t.startswith("__") or t.startswith("loc-") or t.startswith("cl-") or t.startswith("poss-") \
        or t.startswith("neg-") or t.startswith("negalp-") or "+" in t or bool(re.search(r"[a-z]", t))


def lstats(ls):
    L = [len(toks(l)) for l in ls]
    return {"n": len(L), "mean": round(st.mean(L), 3), "median": st.median(L), "max": max(L), "min": min(L),
            "n_empty": sum(1 for x in L if x == 0), "n_gt50": sum(1 for x in L if x > 50)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = {}
    D = {v: {s: {k: lines(BASE / v / f"phoenix2014T.{s}.{k}") for k in ("de", "gloss")} for s in SPLITS}
         for v in ("nslt_text", "official_gloss")}
    # alignment between variants
    R["alignment"] = {}
    for s in SPLITS:
        a_, b_ = D["nslt_text"][s], D["official_gloss"][s]
        R["alignment"][s] = {
            "n_nslt": len(a_["de"]), "n_official": len(b_["de"]),
            "src_identical_lines": sum(x.strip() == y.strip() for x, y in zip(a_["de"], b_["de"])),
            "gloss_identical_lines": sum(x.strip() == y.strip() for x, y in zip(a_["gloss"], b_["gloss"])),
            "de_gloss_count_match_nslt": len(a_["de"]) == len(a_["gloss"]),
        }
    # lengths + special tokens
    R["lengths"] = {}; R["special_token_frac"] = {}; R["top_special"] = {}
    for v in D:
        for s in SPLITS:
            g = D[v][s]["gloss"]
            R["lengths"][f"{v}/{s}/gloss"] = lstats(g)
            R["lengths"][f"{v}/{s}/de"] = lstats(D[v][s]["de"])
            T = [t for l in g for t in toks(l)]
            sp = [t for t in T if special(t)]
            R["special_token_frac"][f"{v}/{s}"] = round(len(sp) / len(T), 4)
            R["top_special"][f"{v}/{s}"] = Counter(sp).most_common(12)
    # vocab coverage: types in dev/test refs not seen in each train target
    R["coverage"] = {}
    for v in D:
        trT = Counter(t for l in D[v]["train"]["gloss"] for t in toks(l))
        trS = Counter(t for l in D[v]["train"]["de"] for t in toks(l))
        vocab_g = set(lines(BASE / v / "phoenix2014T.vocab.gloss"))
        vocab_d = set(lines(BASE / v / "phoenix2014T.vocab.de"))
        for s in ("dev", "test"):
            ref = [t for l in D["nslt_text"][s]["gloss"] for t in toks(l)]   # evaluation references
            src = [t for l in D["nslt_text"][s]["de"] for t in toks(l)]
            R["coverage"][f"train={v}/eval={s}"] = {
                "train_gloss_types": len(trT), "vocab_gloss_size": len(vocab_g),
                "ref_token_oov_rate_vs_train": round(sum(t not in trT for t in ref) / len(ref), 4),
                "ref_token_oov_rate_vs_vocab": round(sum(t not in vocab_g for t in ref) / len(ref), 4),
                "src_token_oov_rate_vs_vocab": round(sum(t not in vocab_d for t in src) / len(src), 4),
                "ref_unigram_upper_bound_note": "OOV ref tokens can never be matched",
            }
    # duplicates and leakage (exact German sentence)
    tr_de = Counter(l.strip() for l in D["nslt_text"]["train"]["de"])
    R["duplicates"] = {s: {"dup_src_within": sum(c - 1 for c in Counter(l.strip() for l in D["nslt_text"][s]["de"]).values() if c > 1)}
                       for s in SPLITS}
    R["leakage"] = {s: {"src_in_train": sum(l.strip() in tr_de for l in D["nslt_text"][s]["de"]),
                        "n": len(D["nslt_text"][s]["de"])} for s in ("dev", "test")}
    # annotation-style mismatch: dev/test refs of NSLT vs official
    R["eval_refs_nslt_equals_official"] = {s: R["alignment"][s]["gloss_identical_lines"] == R["alignment"][s]["n_nslt"]
                                          for s in ("dev", "test")}
    # Token-level overlap between NSLT train gloss (complex) and official train (simple)
    a_, b_ = D["nslt_text"]["train"]["gloss"], D["official_gloss"]["train"]["gloss"]
    from slp_bleu import bleu4  # noqa: E402  (local helper below)
    R["train_complex_vs_simple_bleu4"] = bleu4(b_, a_)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(R, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    import sys, types
    from slp.evaluation.nmt_metrics import evaluate_lines
    m = types.ModuleType("slp_bleu"); m.bleu4 = lambda hyp, ref: evaluate_lines(hyp, ref)["bleu4"]
    sys.modules["slp_bleu"] = m
    main()
