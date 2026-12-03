"""Gloss -> mean skeletal sequence lookup table (Stoll et al. Sec. 3.2).

A: group normalised skeletal sequences by gloss using the gloss annotations,
DTW-align each group to a reference example, average (Eq. 6); at inference the
mean sequences of the predicted glosses are concatenated.

C (PHOENIX14T provides only *sentence-level* gloss sequences, no gloss time
boundaries -- see docs/DATASET.md):
  * ``segment="uniform"`` (baseline): split a sentence's frames into equal-length
    contiguous chunks, one per gloss.
  * ``segment="dtw_refine"`` (improvement candidate): iterate (i) build templates,
    (ii) re-segment every sentence by aligning the concatenated templates to
    the observed sequence with DTW, (iii) rebuild templates.
  * Unknown glosses at inference (not in the table) are skipped (``on_unknown``
    = "skip") or replaced by a hold of the previous pose ("hold").
  * Transition between consecutive templates: none (paper) or linear blending
    over ``blend`` frames (improvement candidate).
"""
from __future__ import annotations

import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .dtw import dtw_mean, dtw_path, frame_cost, medoid_index


def uniform_segments(n_frames: int, n_glosses: int) -> List[Tuple[int, int]]:
    """Contiguous [start, end) chunks; every gloss gets >= 1 frame if possible."""
    if n_glosses == 0:
        return []
    edges = np.linspace(0, n_frames, n_glosses + 1)
    edges = np.round(edges).astype(int)
    segs = []
    for g in range(n_glosses):
        s, e = edges[g], edges[g + 1]
        if e <= s:
            e = min(s + 1, n_frames)
            s = max(e - 1, 0)
        segs.append((int(s), int(e)))
    return segs


def segment_by_templates(seq: np.ndarray, templates: Sequence[np.ndarray]) -> List[Tuple[int, int]]:
    """Align concatenated templates to ``seq`` with DTW; each gloss's boundary is
    the span of observed frames matched to its template frames."""
    concat = np.concatenate(templates, 0)
    owner = np.concatenate([np.full(len(t), k) for k, t in enumerate(templates)])
    _, path = dtw_path(frame_cost(seq, concat))
    first = {}
    last = {}
    for i_obs, i_tpl in path:
        k = owner[i_tpl]
        first.setdefault(k, i_obs)
        last[k] = i_obs
    segs = []
    prev_end = 0
    for k in range(len(templates)):
        s = max(first.get(k, prev_end), prev_end)
        e = max(last.get(k, s) + 1, s + 1)
        e = min(e, len(seq))
        s = min(s, e - 1) if e > 0 else 0
        segs.append((int(s), int(e)))
        prev_end = e if e < len(seq) else len(seq) - 1
    return segs


@dataclass
class GlossLUT:
    templates: Dict[str, np.ndarray] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)
    meta: Dict[str, object] = field(default_factory=dict)

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, sequences: Sequence[np.ndarray], glosses: Sequence[Sequence[str]],
              segment: str = "uniform", reference: str = "first", min_count: int = 1,
              max_examples: Optional[int] = 200, refine_iters: int = 2,
              band: Optional[int] = None, seed: int = 0) -> "GlossLUT":
        rng = np.random.default_rng(seed)
        segs = [uniform_segments(len(s), len(g)) for s, g in zip(sequences, glosses)]
        lut = cls._from_segments(sequences, glosses, segs, reference, min_count, max_examples, band, rng)
        if segment == "dtw_refine":
            for it in range(refine_iters):
                new_segs = []
                for s, g, old in zip(sequences, glosses, segs):
                    tpls = [lut.templates.get(x) for x in g]
                    if any(t is None for t in tpls) or len(s) < len(g):
                        new_segs.append(old); continue
                    new_segs.append(segment_by_templates(s, tpls))
                segs = new_segs
                lut = cls._from_segments(sequences, glosses, segs, reference, min_count, max_examples, band, rng)
        elif segment != "uniform":
            raise ValueError(segment)
        lut.meta.update({"segment": segment, "reference": reference, "min_count": min_count,
                         "max_examples": max_examples, "refine_iters": refine_iters if segment != "uniform" else 0})
        lut.meta["segments"] = segs
        return lut

    @classmethod
    def _from_segments(cls, sequences, glosses, segs, reference, min_count, max_examples, band, rng):
        groups: Dict[str, List[np.ndarray]] = defaultdict(list)
        for seq, gl, sg in zip(sequences, glosses, segs):
            for g, (s, e) in zip(gl, sg):
                chunk = seq[s:e]
                if len(chunk) > 0 and np.isfinite(chunk).any():
                    groups[g].append(chunk)
        lut = cls()
        for g, ex in groups.items():
            lut.counts[g] = len(ex)
            if len(ex) < min_count:
                continue
            if max_examples and len(ex) > max_examples:
                ex = [ex[i] for i in sorted(rng.choice(len(ex), max_examples, replace=False))]
            ref_i = 0 if reference == "first" else medoid_index(ex, band, rng=rng)
            tpl, _ = dtw_mean(ex, ref_i, band)
            lut.templates[g] = tpl
        return lut

    # -------------------------------------------------------------- inference
    def sequence_for(self, glosses: Sequence[str], on_unknown: str = "skip", blend: int = 0
                     ) -> Tuple[np.ndarray, List[Tuple[str, int, int]]]:
        parts: List[np.ndarray] = []
        spans: List[Tuple[str, int, int]] = []
        t = 0
        for g in glosses:
            tpl = self.templates.get(g)
            if tpl is None:
                if on_unknown == "hold" and parts:
                    tpl = np.repeat(parts[-1][-1:], 5, 0)
                else:
                    continue
            tpl = tpl.copy()
            if blend > 0 and parts:
                prev_last = parts[-1][-1]
                n = min(blend, len(tpl))
                w = (np.arange(1, n + 1) / (n + 1))[:, None, None]
                tpl[:n] = (1 - w) * prev_last + w * tpl[:n]
            parts.append(tpl)
            spans.append((g, t, t + len(tpl)))
            t += len(tpl)
        if not parts:
            return np.zeros((0,) + next(iter(self.templates.values())).shape[1:], np.float32), spans
        return np.concatenate(parts, 0), spans

    # --------------------------------------------------------------- persist
    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({"templates": self.templates, "counts": self.counts, "meta": self.meta}, f)

    @classmethod
    def load(cls, path: str) -> "GlossLUT":
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(d["templates"], d["counts"], d["meta"])
