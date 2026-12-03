"""Dynamic Time Warping and the DTW mean of Stoll et al. Eq. (6).

  Skel_gloss = (1/i) * sum_j DTW(Skel_norm_j, Skel_norm_0)

A: align every example of a gloss to a reference example (index 0) with DTW and
average.  C (our reading): ``DTW(a, ref)`` returns ``a`` warped onto the time
axis of ``ref`` -- for each reference frame, the mean of the frames of ``a``
matched to it on the optimal path -- so all warped sequences share the
reference length and can be averaged frame-wise.  Frame distance: Euclidean
distance between flattened joint vectors over joints observed in both frames
(NaN-aware; frames with no common joint cost ``nan_cost``).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np


def frame_cost(a: np.ndarray, b: np.ndarray, nan_cost: float = 1e3) -> np.ndarray:
    """a: [Ta,J,2], b: [Tb,J,2] -> [Ta,Tb] mean per-joint Euclidean distance."""
    d = np.linalg.norm(a[:, None] - b[None, :], axis=-1)   # [Ta,Tb,J]
    valid = np.isfinite(d)
    cnt = valid.sum(-1)
    s = np.where(valid, d, 0.0).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = s / cnt
    c[cnt == 0] = nan_cost
    return c


def dtw_path(cost: np.ndarray, band: Optional[int] = None) -> Tuple[float, List[Tuple[int, int]]]:
    """Classic DTW (steps (1,0),(0,1),(1,1)); optional Sakoe-Chiba band."""
    Ta, Tb = cost.shape
    D = np.full((Ta + 1, Tb + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, Ta + 1):
        if band is None:
            j0, j1 = 1, Tb
        else:
            c = int(round(i * Tb / Ta))
            j0, j1 = max(1, c - band), min(Tb, c + band)
        for j in range(j0, j1 + 1):
            D[i, j] = cost[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    if not np.isfinite(D[Ta, Tb]):
        raise ValueError("band too narrow for DTW")
    i, j = Ta, Tb
    path = [(i - 1, j - 1)]
    while i > 1 or j > 1:
        cands = []
        if i > 1 and j > 1:
            cands.append((D[i - 1, j - 1], i - 1, j - 1))
        if i > 1:
            cands.append((D[i - 1, j], i - 1, j))
        if j > 1:
            cands.append((D[i, j - 1], i, j - 1))
        _, i, j = min(cands, key=lambda x: x[0])
        path.append((i - 1, j - 1))
    path.reverse()
    return float(D[Ta, Tb]), path


def warp_to_reference(a: np.ndarray, ref: np.ndarray, band: Optional[int] = None
                      ) -> Tuple[np.ndarray, float]:
    """DTW(a, ref): a warped onto ref's time axis -> ([T_ref,J,2], dtw cost)."""
    dist, path = dtw_path(frame_cost(a, ref), band)
    T_ref = len(ref)
    acc = np.zeros((T_ref,) + a.shape[1:], np.float64)
    cnt = np.zeros((T_ref,) + a.shape[1:], np.float64)
    for ia, ir in path:
        v = a[ia]
        ok = np.isfinite(v)
        acc[ir][ok] += v[ok]
        cnt[ir][ok] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        out = acc / cnt
    out[cnt == 0] = np.nan
    return out.astype(np.float32), dist


def dtw_mean(examples: Sequence[np.ndarray], ref_index: int = 0, band: Optional[int] = None
             ) -> Tuple[np.ndarray, np.ndarray]:
    """Eq. (6).  Returns (mean template [T_ref,J,2], per-example DTW costs).
    The reference itself is included (DTW(ref, ref) = ref)."""
    ref = examples[ref_index]
    warped, costs = [], []
    for e in examples:
        w, c = warp_to_reference(e, ref, band)
        warped.append(w); costs.append(c)
    W = np.stack(warped)
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(W, axis=0) if np.isfinite(W).any() else W[0]
    return mean.astype(np.float32), np.asarray(costs)


def medoid_index(examples: Sequence[np.ndarray], band: Optional[int] = None,
                 max_candidates: int = 15, rng: Optional[np.random.Generator] = None) -> int:
    """Improvement candidate (not in paper): reference = DTW medoid of a candidate subset."""
    n = len(examples)
    idx = np.arange(n)
    if n > max_candidates:
        idx = (rng or np.random.default_rng(0)).choice(n, max_candidates, replace=False)
    best, best_cost = 0, np.inf
    for i in idx:
        tot = sum(dtw_path(frame_cost(examples[k], examples[i]), band)[0] / (len(examples[k]) + len(examples[i]))
                  for k in idx if k != i)
        if tot < best_cost:
            best, best_cost = int(i), tot
    return best
