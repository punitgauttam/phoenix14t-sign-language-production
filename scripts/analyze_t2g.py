#!/usr/bin/env python
"""Text2Gloss error analysis: per-sentence scores, edit operations, length stats,
special-gloss behaviour, confusions.  CPU only.

  python scripts/analyze_t2g.py --hyp H --ref R --src S --train-ref TRAIN_GLOSS --out OUT.json [--md OUT.md]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from slp.evaluation.nmt_metrics import compute_bleu, evaluate_lines


def align(h, r):
    """Levenshtein alignment -> list of ops (op, hyp_tok, ref_tok)."""
    n, m = len(h), len(r)
    D = np.zeros((n + 1, m + 1), int)
    D[:, 0] = np.arange(n + 1); D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (h[i - 1] != r[j - 1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (h[i - 1] != r[j - 1]):
            ops.append(("C" if h[i - 1] == r[j - 1] else "S", h[i - 1], r[j - 1])); i -= 1; j -= 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            ops.append(("I", h[i - 1], None)); i -= 1
        else:
            ops.append(("D", None, r[j - 1])); j -= 1
    return ops[::-1]


def category(g: str) -> str:
    if g.startswith("__"):
        return "special(__ON__/__OFF__/...)"
    if g.startswith("loc-"):
        return "loc-"
    if g.startswith("cl-"):
        return "cl-"
    if g == "IX":
        return "IX"
    if re.search(r"\d", g):
        return "number"
    return "lexical"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hyp", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--src", required=True); ap.add_argument("--train-ref", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--md", default=None)
    ap.add_argument("--examples", type=int, default=15)
    a = ap.parse_args()
    H = Path(a.hyp).read_text(encoding="utf-8").splitlines()
    R = Path(a.ref).read_text(encoding="utf-8").splitlines()
    S = Path(a.src).read_text(encoding="utf-8").splitlines()
    train_cnt = Counter(t for l in Path(a.train_ref).read_text(encoding="utf-8").splitlines() for t in l.split())
    corpus = evaluate_lines(H, R)
    per, ops_all = [], Counter()
    sub_pairs, del_tok, ins_tok = Counter(), Counter(), Counter()
    cat_ref, cat_hit = Counter(), Counter()
    freq_bins = {"oov": [0, 0], "1-4": [0, 0], "5-49": [0, 0], "50+": [0, 0]}
    for h, r, s in zip(H, R, S):
        ht, rt = h.split(), r.split()
        b = compute_bleu([[rt]], [ht], 4, smooth=True)[0] * 100 if ht else 0.0
        ops = align(ht, rt)
        c = Counter(o[0] for o in ops); ops_all.update(c)
        for o, x, y in ops:
            if o == "S": sub_pairs[(y, x)] += 1
            if o == "D": del_tok[y] += 1
            if o == "I": ins_tok[x] += 1
            if y is not None:
                cat_ref[category(y)] += 1; cat_hit[category(y)] += (o == "C")
                f = train_cnt.get(y, 0)
                k = "oov" if f == 0 else "1-4" if f < 5 else "5-49" if f < 50 else "50+"
                freq_bins[k][0] += 1; freq_bins[k][1] += (o == "C")
        wer = (c["S"] + c["D"] + c["I"]) / max(len(rt), 1)
        per.append({"src": s, "ref": r, "hyp": h, "sent_bleu4_smoothed": b, "wer": wer,
                    "len_hyp": len(ht), "len_ref": len(rt), "ops": dict(c)})
    lh, lr = np.array([p["len_hyp"] for p in per]), np.array([p["len_ref"] for p in per])
    buckets = {}
    for lo, hi in [(1, 4), (5, 8), (9, 12), (13, 100)]:
        m = (lr >= lo) & (lr <= hi)
        if m.any():
            buckets[f"{lo}-{hi}"] = {"n": int(m.sum()), "mean_len_hyp": float(lh[m].mean()), "mean_len_ref": float(lr[m].mean()),
                                     "bleu4": evaluate_lines([H[i] for i in np.where(m)[0]], [R[i] for i in np.where(m)[0]])["bleu4"],
                                     "mean_wer": float(np.mean([per[i]["wer"] for i in np.where(m)[0]]))}
    n_ref = sum(len(r.split()) for r in R)
    res = {
        "corpus_metrics": corpus,
        "wer_corpus": (ops_all["S"] + ops_all["D"] + ops_all["I"]) / n_ref,
        "ops": {k: ops_all[k] / n_ref for k in "CSDI"},
        "length": {"mean_hyp": float(lh.mean()), "mean_ref": float(lr.mean()), "frac_shorter": float((lh < lr).mean()),
                   "frac_longer": float((lh > lr).mean()), "exact_match": float(np.mean([h == r for h, r in zip(H, R)]))},
        "by_ref_length": buckets,
        "recall_by_category": {k: {"n": cat_ref[k], "recall": cat_hit[k] / cat_ref[k]} for k in cat_ref},
        "recall_by_train_freq": {k: {"n": v[0], "recall": (v[1] / v[0]) if v[0] else None} for k, v in freq_bins.items()},
        "top_substitutions_ref->hyp": [[f"{a}->{b}", n] for (a, b), n in sub_pairs.most_common(20)],
        "top_deletions": del_tok.most_common(20), "top_insertions": ins_tok.most_common(20),
        "worst_examples": sorted(per, key=lambda p: p["sent_bleu4_smoothed"])[: a.examples],
        "best_examples": sorted(per, key=lambda p: -p["sent_bleu4_smoothed"])[: a.examples],
    }
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    if a.md:
        L = [f"# Text2Gloss error analysis\n", f"hyp: `{a.hyp}`\n",
             "| metric | value |", "|---|---|"]
        for k in ["bleu1", "bleu2", "bleu3", "bleu4", "rougeL_tfnmt", "len_ratio"]:
            L.append(f"| {k} | {corpus[k]:.2f} |")
        L.append(f"| WER | {res['wer_corpus']*100:.2f} |")
        L += ["", "Ops / ref token: " + ", ".join(f"{k}={v:.3f}" for k, v in res["ops"].items()), "",
              "## Recall by gloss category", "| cat | n | recall |", "|---|---|---|"]
        L += [f"| {k} | {v['n']} | {v['recall']:.3f} |" for k, v in res["recall_by_category"].items()]
        L += ["", "## Recall by train frequency", "| freq | n | recall |", "|---|---|---|"]
        L += [f"| {k} | {v['n']} | {v['recall'] if v['recall'] is None else round(v['recall'],3)} |" for k, v in res["recall_by_train_freq"].items()]
        L += ["", "## By reference length", "| len | n | hyp len | ref len | BLEU-4 | WER |", "|---|---|---|---|---|---|"]
        L += [f"| {k} | {v['n']} | {v['mean_len_hyp']:.2f} | {v['mean_len_ref']:.2f} | {v['bleu4']:.2f} | {v['mean_wer']:.3f} |" for k, v in buckets.items()]
        L += ["", "## Top substitutions (ref->hyp)", ", ".join(f"{a} ({n})" for a, n in res["top_substitutions_ref->hyp"][:15]),
              "", "## Top deletions", ", ".join(f"{a} ({n})" for a, n in res["top_deletions"][:15]),
              "", "## Top insertions", ", ".join(f"{a} ({n})" for a, n in res["top_insertions"][:15]),
              "", "## Worst examples", "| src | ref | hyp |", "|---|---|---|"]
        L += [f"| {p['src']} | {p['ref']} | {p['hyp']} |" for p in res["worst_examples"][:10]]
        Path(a.md).write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ["wer_corpus", "ops", "length", "recall_by_category", "recall_by_train_freq"]}, indent=1))


if __name__ == "__main__":
    main()
