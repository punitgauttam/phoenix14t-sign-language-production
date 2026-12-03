"""Text-to-gloss metrics, ported exactly from the authors' evaluation code.

Provenance (category B -- discoverable from authors' implementation):
  * BLEU: ``third_party/tf-nmt-1.2/nmt/scripts/bleu.py`` (identical, modulo
    indentation, to ``third_party/nslt/nslt/scripts/bleu.py``).  Corpus-level
    BLEU, no smoothing, uniform n-gram weights up to ``max_order``, brevity
    penalty from the *shortest* reference.  NSLT's ``evaluation_utils._bleu``
    loops ``max_order`` over 1..4, which is how BLEU-1..BLEU-4 in the paper's
    Table 1 were (we believe) obtained.
  * ROUGE: ``third_party/tf-nmt-1.2/nmt/scripts/rouge.py``.  "ROUGE-L F1" in the
    paper is ``rouge_l/f_score``: *sentence-level* LCS F-measure averaged over
    sentences, with the unusual choice ``beta = P_lcs / R_lcs`` (NOT beta=1).
    We reproduce that quirk so numbers are comparable; a standard beta=1
    variant is exposed separately and is clearly labelled.
  * Tokenisation: lines are ``strip()``-ed and split on a single space
    (``line.split(" ")``), exactly as ``evaluation_utils._clean`` + ``split(" ")``.

Do not "improve" these functions: comparability with Table 1 depends on them.
"""
from __future__ import annotations

import collections
import math
from typing import Dict, Iterable, List, Sequence, Tuple

# --------------------------------------------------------------------------- BLEU


def _get_ngrams(segment: Sequence[str], max_order: int) -> collections.Counter:
    ngram_counts: collections.Counter = collections.Counter()
    for order in range(1, max_order + 1):
        for i in range(0, len(segment) - order + 1):
            ngram_counts[tuple(segment[i:i + order])] += 1
    return ngram_counts


def compute_bleu(reference_corpus: Sequence[Sequence[Sequence[str]]],
                 translation_corpus: Sequence[Sequence[str]],
                 max_order: int = 4,
                 smooth: bool = False) -> Tuple[float, List[float], float, float, int, int]:
    """Verbatim logic of tf-nmt ``scripts/bleu.py::compute_bleu``."""
    matches_by_order = [0] * max_order
    possible_matches_by_order = [0] * max_order
    reference_length = 0
    translation_length = 0
    for references, translation in zip(reference_corpus, translation_corpus):
        reference_length += min(len(r) for r in references)
        translation_length += len(translation)
        merged_ref_ngram_counts: collections.Counter = collections.Counter()
        for reference in references:
            merged_ref_ngram_counts |= _get_ngrams(reference, max_order)
        translation_ngram_counts = _get_ngrams(translation, max_order)
        overlap = translation_ngram_counts & merged_ref_ngram_counts
        for ngram in overlap:
            matches_by_order[len(ngram) - 1] += overlap[ngram]
        for order in range(1, max_order + 1):
            possible_matches = len(translation) - order + 1
            if possible_matches > 0:
                possible_matches_by_order[order - 1] += possible_matches

    precisions = [0.0] * max_order
    for i in range(0, max_order):
        if smooth:
            precisions[i] = (matches_by_order[i] + 1.0) / (possible_matches_by_order[i] + 1.0)
        elif possible_matches_by_order[i] > 0:
            precisions[i] = float(matches_by_order[i]) / possible_matches_by_order[i]
        else:
            precisions[i] = 0.0

    if min(precisions) > 0:
        p_log_sum = sum((1.0 / max_order) * math.log(p) for p in precisions)
        geo_mean = math.exp(p_log_sum)
    else:
        geo_mean = 0.0

    ratio = float(translation_length) / reference_length
    bp = 1.0 if ratio > 1.0 else math.exp(1 - 1.0 / ratio)
    return geo_mean * bp, precisions, bp, ratio, translation_length, reference_length


# -------------------------------------------------------------------------- ROUGE


def _lcs_len(x: Sequence[str], y: Sequence[str]) -> int:
    n, m = len(x), len(y)
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        cur = [0] * (m + 1)
        xi = x[i - 1]
        for j in range(1, m + 1):
            cur[j] = prev[j - 1] + 1 if xi == y[j - 1] else max(prev[j], cur[j - 1])
        prev = cur
    return prev[m]


def _f_p_r_lcs_tfnmt(llcs: int, m: int, n: int) -> Tuple[float, float, float]:
    """tf-nmt ``_f_p_r_lcs`` (beta = P/R quirk)."""
    r_lcs = llcs / m
    p_lcs = llcs / n
    beta = p_lcs / (r_lcs + 1e-12)
    num = (1 + (beta ** 2)) * r_lcs * p_lcs
    denom = r_lcs + ((beta ** 2) * p_lcs)
    return num / (denom + 1e-12), p_lcs, r_lcs


def _split_into_words(sentences: Iterable[str]) -> List[str]:
    out: List[str] = []
    for s in sentences:
        out.extend(s.split(" "))
    return out


def rouge_l_tfnmt(hypotheses: Sequence[str], references: Sequence[str]) -> Dict[str, float]:
    """Mean sentence-level ROUGE-L exactly as tf-nmt ``rouge.rouge``."""
    fs, ps, rs = [], [], []
    for hyp, ref in zip(hypotheses, references):
        ref_w = _split_into_words([ref])
        hyp_w = _split_into_words([hyp])
        f, p, r = _f_p_r_lcs_tfnmt(_lcs_len(hyp_w, ref_w), len(ref_w), len(hyp_w))
        fs.append(f); ps.append(p); rs.append(r)
    k = max(len(fs), 1)
    return {"rouge_l/f_score": sum(fs) / k, "rouge_l/p_score": sum(ps) / k,
            "rouge_l/r_score": sum(rs) / k}


def rouge_l_f1_standard(hypotheses: Sequence[str], references: Sequence[str]) -> float:
    """Supplementary, NOT paper-comparable: mean sentence-level LCS F1 (beta=1)."""
    tot = 0.0
    for hyp, ref in zip(hypotheses, references):
        h, r = hyp.split(), ref.split()
        l = _lcs_len(h, r)
        if l == 0 or not h or not r:
            continue
        p, rc = l / len(h), l / len(r)
        tot += 2 * p * rc / (p + rc)
    return tot / max(len(hypotheses), 1)


# ------------------------------------------------------------------------ driver


def _clean(line: str) -> str:
    return line.strip()


def evaluate_lines(hypotheses: Sequence[str], references: Sequence[str]) -> Dict[str, float]:
    """Paper-protocol metrics (percent): BLEU-1..4 and ROUGE-L(tf-nmt)."""
    if len(hypotheses) != len(references):
        raise ValueError(f"hyp/ref length mismatch: {len(hypotheses)} vs {len(references)}")
    hyps = [_clean(h) for h in hypotheses]
    refs = [_clean(r) for r in references]
    ref_corpus = [[r.split(" ")] for r in refs]
    hyp_corpus = [h.split(" ") for h in hyps]
    out: Dict[str, float] = {}
    for n in range(1, 5):
        bleu, prec, bp, ratio, tl, rl = compute_bleu(ref_corpus, hyp_corpus, max_order=n)
        out[f"bleu{n}"] = 100.0 * bleu
    out["bleu4_bp"] = bp
    out["len_ratio"] = ratio
    out["hyp_len"] = float(tl)
    out["ref_len"] = float(rl)
    for i, p in enumerate(prec, 1):
        out[f"prec{i}"] = 100.0 * p
    out["rougeL_tfnmt"] = 100.0 * rouge_l_tfnmt(hyps, refs)["rouge_l/f_score"]
    out["rougeL_f1_beta1_supplementary"] = 100.0 * rouge_l_f1_standard(hyps, refs)
    return out


def evaluate_files(hyp_file: str, ref_file: str) -> Dict[str, float]:
    with open(hyp_file, encoding="utf-8") as fh:
        hyps = fh.readlines()
    with open(ref_file, encoding="utf-8") as fr:
        refs = fr.readlines()
    return evaluate_lines(hyps, refs)
