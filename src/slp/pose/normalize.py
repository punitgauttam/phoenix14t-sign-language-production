"""Skeleton normalisation, Stoll et al. Eq. (3)-(5).

  (3) Skel_T    = Skel + (N_ref - N_in)
  (4) f         = |Sl_ref - Sr_ref| / |Sl_in - Sr_in|
  (5) Skel_norm = N_ref + (Skel_T - N_ref) * f

A: the three equations.  C (our interpretation, recorded in METHOD_IMPLEMENTATION.md):
  * ``abs(.)`` of a 2D difference is read as the Euclidean norm (one isotropic
    scale).  The per-axis reading is available via ``per_axis=True``.
  * The paper applies the transform per *skeleton*; ``mode="frame"`` (default,
    literal) normalises every frame with its own neck/shoulders.
    ``mode="sequence"`` uses the per-sequence median neck and shoulder width
    (keeps the signer's body sway; an improvement candidate, not the paper).
  * Frames whose neck or either shoulder is missing, or whose shoulder width is
    below ``min_shoulder`` pixels, cannot be normalised and become NaN.
Note: Eq. (3)+(5) simplify to  N_ref + (Skel - N_in) * f.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .joints import L_SHO, NECK, R_SHO


def shoulder_width(skel: np.ndarray, per_axis: bool = False) -> np.ndarray:
    d = skel[..., L_SHO, :2] - skel[..., R_SHO, :2]
    return np.abs(d) if per_axis else np.linalg.norm(d, axis=-1)


def normalise_frame(skel: np.ndarray, ref: np.ndarray, per_axis: bool = False,
                    min_shoulder: float = 1e-3) -> np.ndarray:
    """skel, ref: [J,2+] -> [J,2]; literal Eq. (3)-(5)."""
    n_ref, n_in = ref[NECK, :2], skel[NECK, :2]
    skel_t = skel[:, :2] + (n_ref - n_in)                          # (3)
    w_in = shoulder_width(skel, per_axis)
    w_ref = shoulder_width(ref, per_axis)
    bad = np.any(~np.isfinite(w_in)) or np.any(np.asarray(w_in) < min_shoulder)
    if bad or not np.all(np.isfinite(n_in)):
        return np.full((skel.shape[0], 2), np.nan, dtype=np.float32)
    f = w_ref / w_in                                                # (4)
    return (n_ref + (skel_t - n_ref) * f).astype(np.float32)       # (5)


def normalise_sequence(seq: np.ndarray, ref: np.ndarray, mode: str = "frame",
                       per_axis: bool = False, min_shoulder: float = 1e-3) -> np.ndarray:
    """seq: [T,J,2+] -> [T,J,2] (NaN where joints/frames are missing)."""
    if mode == "frame":
        return np.stack([normalise_frame(s, ref, per_axis, min_shoulder) for s in seq]) \
            if len(seq) else np.zeros((0, ref.shape[0], 2), np.float32)
    if mode == "sequence":
        n_in = np.nanmedian(seq[:, NECK, :2], axis=0)
        w_in = np.nanmedian(shoulder_width(seq, per_axis), axis=0)
        if not np.all(np.isfinite(n_in)) or np.any(~np.isfinite(w_in)) or np.any(w_in < min_shoulder):
            return np.full(seq.shape[:2] + (2,), np.nan, np.float32)
        f = shoulder_width(ref, per_axis) / w_in
        return (ref[NECK, :2] + (seq[..., :2] - n_in) * f).astype(np.float32)
    raise ValueError(mode)


def denormalise(seq: np.ndarray, ref: np.ndarray, target: np.ndarray,
                per_axis: bool = False) -> np.ndarray:
    """Map a skeleton normalised to ``ref`` onto the body of ``target`` (inverse of 5)."""
    f = shoulder_width(target, per_axis) / shoulder_width(ref, per_axis)
    return target[NECK, :2] + (seq[..., :2] - ref[NECK, :2]) * f


def interpolate_missing(seq: np.ndarray, max_gap: Optional[int] = None) -> np.ndarray:
    """Linear temporal interpolation of NaN coordinates per joint (edges: nearest).
    Gaps longer than ``max_gap`` frames stay NaN.  Used before normalisation when
    neck/shoulders flicker; not described in the paper (C)."""
    out = seq.copy()
    T = len(seq)
    if T == 0:
        return out
    t = np.arange(T)
    for j in range(seq.shape[1]):
        for c in range(2):
            v = out[:, j, c]
            ok = np.isfinite(v)
            if ok.sum() == 0 or ok.all():
                continue
            filled = np.interp(t, t[ok], v[ok])
            if max_gap is not None:
                # measure gap lengths
                gap = np.zeros(T, int)
                run = 0
                for i in range(T):
                    run = run + 1 if not ok[i] else 0
                    gap[i] = run
                for i in range(T - 2, -1, -1):
                    if not ok[i] and not ok[i + 1]:
                        gap[i] = gap[i + 1]
                filled[(~ok) & (gap > max_gap)] = np.nan
            out[:, j, c] = filled
    return out


def missing_rate(seq: np.ndarray) -> Tuple[float, np.ndarray]:
    m = ~np.isfinite(seq[..., 0])
    return float(m.mean()) if m.size else 0.0, m.mean(0) if m.size else np.zeros(seq.shape[1])
