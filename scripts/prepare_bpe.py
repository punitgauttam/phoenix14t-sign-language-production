#!/usr/bin/env python
"""Learn BPE (Sennrich et al. 2016) on the *train* German side and apply it to all splits.

Only the source side is segmented (targets stay whole glosses, so gloss-level
BLEU is unaffected).  Merges are learned on train only (no dev/test leakage).
Writes {out}/phoenix2014T.{split}.de, copies .gloss files and vocab.gloss, and
builds {out}/phoenix2014T.vocab.de from the BPE'd train side.

  python scripts/prepare_bpe.py --merges 2000 --out DIR
"""
from __future__ import annotations

import argparse
import collections
import json
import shutil
import os
from pathlib import Path

EOW = "</w>"


def learn(words: collections.Counter, n_merges: int):
    vocab = {tuple(w) + (EOW,): c for w, c in words.items()}
    merges = []
    for _ in range(n_merges):
        pairs = collections.Counter()
        for sym, c in vocab.items():
            for a, b in zip(sym, sym[1:]):
                pairs[(a, b)] += c
        if not pairs:
            break
        best = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))[0]
        merges.append(best)
        new = {}
        for sym, c in vocab.items():
            out, i = [], 0
            while i < len(sym):
                if i < len(sym) - 1 and (sym[i], sym[i + 1]) == best:
                    out.append(sym[i] + sym[i + 1]); i += 2
                else:
                    out.append(sym[i]); i += 1
            new[tuple(out)] = c
        vocab = new
    return merges


def apply_word(w: str, ranks: dict, cache: dict) -> list:
    if w in cache:
        return cache[w]
    sym = list(w) + [EOW]
    while len(sym) > 1:
        cand = [(ranks.get((a, b), 1 << 30), i) for i, (a, b) in enumerate(zip(sym, sym[1:]))]
        r, i = min(cand)
        if r == 1 << 30:
            break
        sym = sym[:i] + [sym[i] + sym[i + 1]] + sym[i + 2:]
    # subword-nmt style: non-final pieces get '@@', final piece drops </w>
    out = [s + "@@" for s in sym[:-1]] + [sym[-1][:-len(EOW)] if sym[-1].endswith(EOW) else sym[-1]]
    out = [p for p in out if p and p != "@@"]
    cache[w] = out
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default=str(Path(os.environ.get("SLP_SCRATCH", Path(__file__).resolve().parents[1] / "scratch")) / "data/phoenix14t/nslt_text"))
    ap.add_argument("--merges", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, out = Path(a.src_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train = (src / "phoenix2014T.train.de").read_text(encoding="utf-8").splitlines()
    merges = learn(collections.Counter(w for l in train for w in l.split()), a.merges)
    ranks = {m: i for i, m in enumerate(merges)}
    cache: dict = {}
    for sp in ("train", "dev", "test"):
        lines = (src / f"phoenix2014T.{sp}.de").read_text(encoding="utf-8").splitlines()
        seg = [" ".join(p for w in l.split() for p in apply_word(w, ranks, cache)) for l in lines]
        (out / f"phoenix2014T.{sp}.de").write_text("\n".join(seg) + "\n", encoding="utf-8")
        shutil.copy(src / f"phoenix2014T.{sp}.gloss", out / f"phoenix2014T.{sp}.gloss")
    shutil.copy(src / "phoenix2014T.vocab.gloss", out / "phoenix2014T.vocab.gloss")
    toks = sorted({t for l in (out / "phoenix2014T.train.de").read_text(encoding="utf-8").splitlines() for t in l.split()})
    (out / "phoenix2014T.vocab.de").write_text("\n".join(["<unk>", "<s>", "</s>"] + toks) + "\n", encoding="utf-8")
    (out / "bpe_merges.json").write_text(json.dumps([list(m) for m in merges]), encoding="utf-8")
    dev = (out / "phoenix2014T.dev.de").read_text(encoding="utf-8").split()
    print(json.dumps({"merges": len(merges), "src_vocab": len(toks) + 3,
                      "dev_unk_rate": sum(t not in set(toks) for t in dev) / len(dev)}))


if __name__ == "__main__":
    main()
