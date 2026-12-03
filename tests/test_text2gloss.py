import random

import pytest
import torch

from slp.text2gloss.beam import beam_search, translate_corpus
from slp.text2gloss.data import ParallelCorpus, tokenize
from slp.text2gloss.model import AttnSeq2Seq, Seq2SeqConfig, TFGRUCell
from slp.text2gloss.vocab import Vocab



@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def tiny(cell="tf", residual=False, dropout=0.0, enc="uni"):
    cfg = Seq2SeqConfig(src_vocab_size=12, tgt_vocab_size=9, num_units=8, num_layers=2,
                        dropout=dropout, residual=residual, cell_type=cell, encoder_type=enc)
    torch.manual_seed(0)
    return AttnSeq2Seq(cfg)


def test_vocab_layout_and_unk():
    v = Vocab(["<unk>", "<s>", "</s>", "a", "b"])
    assert v.encode(["a", "zzz", "b"]) == [3, 0, 4]
    assert v.decode([3, 4, 2, 3]) == ["a", "b"]
    with pytest.raises(ValueError):
        Vocab(["a", "<s>", "</s>"])


def test_tokenize_and_corpus():
    assert tokenize("  a  b c ") == ["a", "b", "c"]
    sv = Vocab(["<unk>", "<s>", "</s>", "x", "y"])
    tv = Vocab(["<unk>", "<s>", "</s>", "P", "Q"])
    c = ParallelCorpus(["x y", "", "y"], ["P", "Q", "Q P"], sv, tv, source_reverse=True)
    assert len(c) == 2                      # empty source dropped (tf-nmt filter)
    assert c.examples[0][0] == [4, 3]       # reversed
    b = c.collate(c.examples)
    assert b.tgt_in[0].tolist()[:2] == [1, 3] and b.tgt_out[0].tolist()[:2] == [3, 2]
    assert b.tgt_len.tolist() == [2, 3]


def test_tf_gru_equations():
    torch.manual_seed(1)
    c = TFGRUCell(3, 4)
    torch.nn.init.normal_(c.gate_kernel); torch.nn.init.normal_(c.cand_kernel)
    x, h = torch.randn(2, 3), torch.randn(2, 4)
    g = torch.sigmoid(torch.cat([x, h], 1) @ c.gate_kernel + c.gate_bias)
    r, u = g[:, :4], g[:, 4:]
    cc = torch.tanh(torch.cat([x, r * h], 1) @ c.cand_kernel + c.cand_bias)
    assert torch.allclose(c(x, h), u * h + (1 - u) * cc)
    assert torch.all(c.gate_bias == 1.0)


@pytest.mark.parametrize("cell,res,enc", [("tf", False, "uni"), ("tf", True, "uni"), ("torch", False, "uni"), ("tf", False, "bi")])
def test_padding_invariance(cell, res, enc):
    """Batched (padded) logits must equal per-example logits (dynamic_rnn masking)."""
    m = tiny(cell, res, enc=enc).eval()
    src = torch.tensor([[3, 4, 5, 6], [7, 8, 0, 0]])
    sl = torch.tensor([4, 2])
    tin = torch.tensor([[1, 3, 4], [1, 5, 2]])
    batched = m(src, sl, tin)
    single = m(src[1:, :2], sl[1:], tin[1:])
    assert torch.allclose(batched[1], single[0], atol=1e-10)


def test_loss_masking():
    m = tiny().eval()
    lg = m(torch.tensor([[3, 4]]), torch.tensor([2]), torch.tensor([[1, 3, 2]]))
    l_full, n = AttnSeq2Seq.loss(lg, torch.tensor([[3, 2, 2]]), torch.tensor([2]))
    assert n.item() == 2
    l_mod, _ = AttnSeq2Seq.loss(lg, torch.tensor([[3, 2, 7]]), torch.tensor([2]))
    assert torch.allclose(l_full, l_mod)    # padded position ignored


def _seq_logprob(m, src, ys, eos):
    s = torch.tensor([src]); sl = torch.tensor([len(src)])
    tin = torch.tensor([[1] + ys]); tout = ys + [eos]
    lg = torch.log_softmax(m(s, sl, tin), -1)[0]
    return sum(lg[t, y].item() for t, y in enumerate(tout))


def test_beam_never_worse_than_greedy_and_exhaustive_small():
    m = tiny().eval()
    rng = random.Random(0)
    for _ in range(5):
        src = [rng.randint(3, 11) for _ in range(rng.randint(1, 3))]
        g = beam_search(m, src, 1, 2, beam_width=1, max_len=3)
        b = beam_search(m, src, 1, 2, beam_width=50, max_len=3)
        def score(y):
            return _seq_logprob(m, src, y, 2) if len(y) < 3 else -1e9
        # complete (eos-terminated) hypotheses only
        if len(g) < 3 and len(b) < 3:
            assert score(b) >= score(g) - 1e-9


def test_translate_corpus_runs():
    m = tiny()
    outs = translate_corpus(m, [[3, 4], [5]], 1, 2, beam_width=3)
    assert len(outs) == 2 and all(2 not in o for o in outs)
    assert m.training  # mode restored


def test_overfit_tiny_copy_task():
    """Sanity: model can learn a reversal mapping on 6 pairs."""
    torch.manual_seed(0)
    cfg = Seq2SeqConfig(src_vocab_size=8, tgt_vocab_size=8, num_units=32, num_layers=1,
                        dropout=0.0, init_op="glorot_normal")
    m = AttnSeq2Seq(cfg)
    pairs = [([3, 4, 5], [5, 4, 3]), ([4, 6], [6, 4]), ([7, 3], [3, 7]),
             ([5, 6, 7], [7, 6, 5]), ([3], [3]), ([6, 5, 4], [4, 5, 6])]
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(300):
        for s, t in pairs:
            lg = m(torch.tensor([s]), torch.tensor([len(s)]), torch.tensor([[1] + t]))
            loss, _ = AttnSeq2Seq.loss(lg, torch.tensor([t + [2]]), torch.tensor([len(t) + 1]))
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    acc = sum(beam_search(m, s, 1, 2, 3) == t for s, t in pairs)
    assert acc == len(pairs)


def test_bi_encoder_backward_reads_reversed():
    m = tiny(enc="bi").eval()
    src = torch.tensor([[3, 4, 5]]); sl = torch.tensor([3])
    mem, _, _, st = m.encode(src, sl)
    assert mem.shape[-1] == 16 and len(st) == 2
    # bw output at position 0 equals running the bw stack over the reversed sequence to its end
    emb = torch.nn.functional.embedding(src.flip(1), m.emb_enc)
    out_b, _ = m._run(m.encoder_bw, emb, torch.ones(1, 3, dtype=torch.bool), 1)
    assert torch.allclose(mem[0, 0, 8:], out_b[0, -1])
