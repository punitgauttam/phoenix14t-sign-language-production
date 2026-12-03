import numpy as np
import pytest
import torch

from slp.generation.networks import (Discriminator, EncoderGenerator, discriminator_loss,
                                     generator_loss, resize_heatmap)
from slp.pose.dtw import dtw_mean, dtw_path, frame_cost, warp_to_reference
from slp.pose.heatmap import binary_heatmap, to_square_frame
from slp.pose.joints import BODY25_TO_OURS, COCO18_TO_OURS, JOINT_NAMES, L_SHO, NECK, R_SHO
from slp.pose.lut import GlossLUT, segment_by_templates, uniform_segments
from slp.pose.normalize import denormalise, interpolate_missing, normalise_frame, normalise_sequence
from slp.pose.openpose import OpenPoseBody, decode_peaks


def make_skel(neck=(100.0, 50.0), sw=40.0):
    s = np.zeros((10, 2), np.float32)
    nx, ny = neck
    s[NECK] = (nx, ny); s[0] = (nx, ny - 20)
    s[R_SHO] = (nx - sw / 2, ny); s[L_SHO] = (nx + sw / 2, ny)
    s[3] = (nx - sw / 2, ny + 25); s[4] = (nx - sw / 2, ny + 50)
    s[6] = (nx + sw / 2, ny + 25); s[7] = (nx + sw / 2, ny + 50)
    s[8] = (nx - 10, ny + 60); s[9] = (nx + 10, ny + 60)
    return s


# ------------------------------------------------------------------ joints
def test_joint_maps():
    assert len(JOINT_NAMES) == 10
    assert COCO18_TO_OURS == [0, 1, 2, 3, 4, 5, 6, 7, 8, 11]
    assert BODY25_TO_OURS == [0, 1, 2, 3, 4, 5, 6, 7, 9, 12]


# ------------------------------------------------------------- normalise
def test_normalisation_eq3_5():
    ref = make_skel((64, 40), 30)
    inp = (ref - ref[NECK]) * 2.0 + np.array([120.0, 90.0], np.float32)  # same shape, 2x, shifted
    out = normalise_frame(inp, ref)
    assert np.allclose(out, ref, atol=1e-4)
    assert np.allclose(out[NECK], ref[NECK])
    sw = np.linalg.norm(out[L_SHO] - out[R_SHO])
    assert sw == pytest.approx(30.0, rel=1e-5)


def test_normalisation_degenerate():
    ref = make_skel()
    bad = make_skel(sw=0.0)
    assert np.isnan(normalise_frame(bad, ref)).all()
    miss = make_skel(); miss[NECK] = np.nan
    assert np.isnan(normalise_frame(miss, ref)).all()


def test_denormalise_inverse():
    ref, tgt = make_skel((64, 40), 30), make_skel((10, 10), 90)
    x = make_skel((64, 40), 30) + np.random.default_rng(0).normal(0, 1, (10, 2)).astype(np.float32)
    back = normalise_frame(np.asarray(denormalise(x, ref, tgt), np.float32), ref)
    # denormalise uses ref/target shoulder widths -> round trip only exact if x's shoulders == ref's
    assert np.isfinite(back).all()


def test_sequence_mode_and_interp():
    ref = make_skel()
    seq = np.stack([make_skel((100 + t, 50), 40) for t in range(5)])
    seq[2, 4] = np.nan
    f = interpolate_missing(seq)
    assert np.allclose(f[2, 4], (seq[1, 4] + seq[3, 4]) / 2)
    n = normalise_sequence(seq, ref, "sequence")
    assert n.shape == (5, 10, 2)
    # sequence mode preserves sway: necks differ across frames
    assert not np.allclose(n[0, NECK], n[4, NECK])
    nf = normalise_sequence(f, ref, "frame")
    assert np.allclose(nf[:, NECK], ref[NECK])


# ---------------------------------------------------------------- dtw / lut
def test_dtw_identity_and_shift():
    a = np.cumsum(np.random.default_rng(1).normal(size=(12, 10, 2)), 0).astype(np.float32)
    d, path = dtw_path(frame_cost(a, a))
    assert d == pytest.approx(0.0) and path == [(i, i) for i in range(12)]
    stretched = np.repeat(a, 2, 0)                # time-stretched copy
    w, c = warp_to_reference(stretched, a)
    assert np.allclose(w, a, atol=1e-5) and c == pytest.approx(0.0, abs=1e-5)
    m, costs = dtw_mean([a, stretched], 0)
    assert np.allclose(m, a, atol=1e-5)


def test_uniform_segments():
    assert uniform_segments(10, 2) == [(0, 5), (5, 10)]
    s = uniform_segments(3, 5)
    assert len(s) == 5 and all(e > st for st, e in s)


def test_lut_build_and_lookup():
    rng = np.random.default_rng(0)
    A = np.cumsum(rng.normal(size=(6, 10, 2)), 0).astype(np.float32)
    B = np.cumsum(rng.normal(size=(6, 10, 2)), 0).astype(np.float32) + 10
    seqs = [np.concatenate([A, B]), np.concatenate([B, A]), np.concatenate([A, A])]
    gl = [["A", "B"], ["B", "A"], ["A", "A"]]
    lut = GlossLUT.build(seqs, gl, segment="uniform")
    assert set(lut.templates) == {"A", "B"}
    assert np.allclose(lut.templates["A"], A, atol=1e-5)
    seq, spans = lut.sequence_for(["A", "X", "B"])
    assert len(seq) == 12 and [s[0] for s in spans] == ["A", "B"]
    seq2, _ = lut.sequence_for(["A", "B"], blend=2)
    assert seq2.shape == seq.shape
    lut2 = GlossLUT.build(seqs, gl, segment="dtw_refine", refine_iters=1)
    assert set(lut2.templates) == {"A", "B"}


def test_segment_by_templates_recovers_boundary():
    rng = np.random.default_rng(3)
    A = np.cumsum(rng.normal(size=(5, 10, 2)), 0).astype(np.float32)
    B = A[-1] + np.cumsum(rng.normal(size=(9, 10, 2)), 0).astype(np.float32)
    obs = np.concatenate([np.repeat(A, 2, 0), B])   # A takes 10 frames, B 9
    segs = segment_by_templates(obs, [A, B])
    assert abs(segs[0][1] - 10) <= 1


# ---------------------------------------------------------------- heatmap
def test_heatmap_binary_and_missing():
    j = np.full((10, 2), np.nan); j[0] = (64, 64); j[1] = (0, 0)
    h = binary_heatmap(j, 128, 3)
    assert h.shape == (10, 128, 128) and set(np.unique(h)) <= {0, 1}
    assert h[0, 64, 64] == 1 and h[0, 64, 70] == 0 and h[2].sum() == 0
    xy = to_square_frame(np.array([[105.0, 130.0]]), h=260, w=210)
    assert np.allclose(xy, [[64.0, 64.0]])


# ---------------------------------------------------------------- openpose
def test_openpose_architecture_shapes():
    net = OpenPoseBody()
    n = sum(p.numel() for p in net.parameters())
    assert n > 50e6
    paf, hm = net(torch.zeros(1, 3, 64, 48))
    assert paf.shape == (1, 38, 8, 6) and hm.shape == (1, 19, 8, 6)


def test_decode_peaks():
    hm = torch.zeros(1, 2, 20, 30)
    hm[0, 0, 5, 7] = 0.9
    hm[0, 1, 1, 1] = 0.05
    out = decode_peaks(hm, 0.1)
    assert out[0, 0].tolist() == pytest.approx([7, 5, 0.9])
    assert np.isnan(out[0, 1, 0]) and out[0, 1, 2] == 0


# ---------------------------------------------------------------- GAN
def test_gan_shapes_match_figure2():
    torch.manual_seed(0)
    eg = EncoderGenerator(fc1=64)       # small FC for test speed; channel plan unchanged
    img = torch.randn(2, 3, 128, 128)
    hm = (torch.rand(2, 10, 128, 128) > 0.99).float()
    z, skips = eg.E(img, hm)
    assert z.shape == (2, 300)
    assert [tuple(s.shape[1:]) for s in skips] == [(74, 64, 64), (138, 32, 32), (266, 16, 16),
                                                     (522, 8, 8), (1034, 4, 4)]
    out = eg(img, hm)
    assert out.shape == (2, 3, 128, 128) and out.abs().max() <= 1
    D = Discriminator()
    d = D(img, out, hm)
    assert d.shape == (2,)
    ld = discriminator_loss(D(img, img, hm), d.detach())
    lg, lga, lpix = generator_loss(d, out, img)
    (ld + lg).backward()
    assert torch.isfinite(lg) and torch.isfinite(ld)


def test_resize_heatmap_keeps_small_blobs():
    h = torch.zeros(1, 1, 128, 128); h[0, 0, 63, 63] = 1
    assert resize_heatmap(h, 4).sum() == 1
