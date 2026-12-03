"""Supplementary metric: BLEU-1..4 exactly as computed by the Saunders et al. (ECCV 2020) code.

ProgressiveTransformersSLP @ ff8b28c, ``metrics.bleu`` -> vendored sacrebleu 1.4.2 ``raw_corpus_bleu``:
corpus BLEU, tokenize="none" (whitespace split), smooth_method="floor" with smooth_value=0 (no smoothing),
use_effective_order=True, single reference, and the repo's modified ``compute_bleu_from_stats`` that returns
``scores[n-1] = BP * exp(mean(log p_1..p_n))`` (cumulative BLEU-n), with ``my_log(0) = -9999999999``.

Re-implemented here (no import of the downloaded code).  The primary project metric remains the tf-nmt
port in ``nmt_metrics.py`` (Stoll et al. protocol); this is reported alongside it for comparability with
Saunders et al.'s Table 1.  The two coincide whenever all n-gram precisions are non-zero (unit-tested).
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Sequence

NGRAM_ORDER = 4


def _my_log(x: float) -> float:
    return -9999999999 if x == 0 else math.log(x)


def _ngrams(toks, n):
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def saunders_bleu(hypotheses: Sequence[str], references: Sequence[str]) -> Dict[str, float]:
    if len(hypotheses) != len(references):
        raise ValueError("hyp/ref length mismatch")
    correct = [0] * NGRAM_ORDER; total = [0] * NGRAM_ORDER; sys_len = ref_len = 0
    for h, r in zip(hypotheses, references):
        ht, rt = h.rstrip().split(), r.rstrip().split()     # sacrebleu: rstrip + tokenize "none" + split()
        sys_len += len(ht); ref_len += len(rt)
        for n in range(1, NGRAM_ORDER + 1):
            hc, rc = _ngrams(ht, n), _ngrams(rt, n)
            correct[n - 1] += sum(min(c, rc[g]) for g, c in hc.items())
            total[n - 1] += max(0, len(ht) - n + 1)
    prec = [0.0] * NGRAM_ORDER
    for n in range(NGRAM_ORDER):
        if total[n] == 0:
            break
        prec[n] = 100.0 * correct[n] / total[n]              # floor smoothing with value 0 == no smoothing
    bp = 1.0 if sys_len >= ref_len else (math.exp(1 - ref_len / sys_len) if sys_len > 0 else 0.0)
    out = {f"sacre_raw_bleu{k}": bp * math.exp(sum(map(_my_log, prec[:k])) / k) for k in range(1, 5)}
    out["sacre_raw_bp"] = bp
    return out
