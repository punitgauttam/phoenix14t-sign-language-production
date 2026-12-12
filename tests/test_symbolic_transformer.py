"""Tests for the Saunders et al. (2020) Symbolic Transformer (CPU, tiny)."""
import json

import pytest
import torch
import yaml

from slp.evaluation.nmt_metrics import evaluate_lines
from slp.evaluation.saunders_metrics import saunders_bleu
from slp.text2gloss import train as T
from slp.text2gloss.beam import beam_search
from slp.text2gloss.transformer import SymbolicTransformer, TransformerConfig


def _model(dropout=0.0, **kw):
    torch.manual_seed(0)
    return SymbolicTransformer(TransformerConfig(src_vocab_size=11, tgt_vocab_size=9, hidden_size=32,
                                                 ff_size=64, num_heads=8, num_layers=2, dropout=dropout, **kw)).eval()


def test_paper_defaults_and_param_shapes():
    c = TransformerConfig(src_vocab_size=2891, tgt_vocab_size=1088)
    assert (c.num_layers, c.num_heads, c.hidden_size, c.ff_size) == (2, 8, 256, 1024)
    m = SymbolicTransformer(c)
    assert m.output_layer.bias is None
    assert all(torch.count_nonzero(p) == 0 for n, p in m.named_parameters()
               if n.endswith("bias") and "ln" not in n)


def test_causal_mask_no_future_leak():
    m = _model()
    src = torch.tensor([[3, 4, 5, 6]]); sl = torch.tensor([4])
    a = torch.tensor([[1, 3, 4, 5, 6]]); b = a.clone(); b[0, 3:] = torch.tensor([7, 8])
    la, lb = m(src, sl, a), m(src, sl, b)
    assert torch.allclose(la[:, :3], lb[:, :3], atol=1e-6) and not torch.allclose(la[:, 3:], lb[:, 3:])


def test_source_padding_invariance():
    m = _model()
    tgt = torch.tensor([[1, 3, 4]])
    l1 = m(torch.tensor([[3, 4, 5]]), torch.tensor([3]), tgt)
    l2 = m(torch.tensor([[3, 4, 5, 0, 0]]), torch.tensor([3]), tgt)
    assert torch.allclose(l1, l2, atol=1e-6)


def test_incremental_decode_equals_full_forward():
    m = _model()
    src = torch.tensor([[3, 4, 5, 6]]); sl = torch.tensor([4]); tgt = torch.tensor([[1, 3, 4, 5]])
    full = m(src, sl, tgt)
    mem, keys, mask, st = m.encode(src, sl)
    attn = mem.new_zeros(1, m.cfg.num_units)
    for t in range(tgt.size(1)):
        lg, attn, st, _ = m.decode_step(tgt[:, t], attn, st, mem, keys, mask)
        assert torch.allclose(lg, full[:, t], atol=1e-5)


def test_overfit_copy_task_and_beam():
    torch.manual_seed(0)
    m = _model(dropout=0.0); m.train()
    data = [([3, 4, 5], [3, 4, 5]), ([6, 7], [6, 7]), ([5, 3, 8, 4], [5, 3, 8, 4])]
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(300):
        for s, t in data:
            src = torch.tensor([s]); tin = torch.tensor([[1] + t]); tout = torch.tensor([t + [2]])
            loss, _ = m.loss(m(src, torch.tensor([len(s)]), tin), tout, torch.tensor([len(t) + 1]))
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    for s, t in data:
        assert beam_search(m, s, 1, 2, beam_width=3) == t


def test_saunders_bleu_equals_tfnmt_when_precisions_nonzero():
    hyp = ["A B C D E", "A B X D", "Q R S T U V"]
    ref = ["A B C D", "A B C D", "Q R S T U"]
    a, b = evaluate_lines(hyp, ref), saunders_bleu(hyp, ref)
    for k in range(1, 5):
        assert abs(a[f"bleu{k}"] - b[f"sacre_raw_bleu{k}"]) < 1e-9


def test_trainer_resume_bit_exact_transformer(tmp_path, monkeypatch):
    from tests.test_t2g_resume import _write_cfg, _ck
    reg = tmp_path / "reg.jsonl"
    monkeypatch.setattr(T, "append_registry", lambda e: reg.open("a", encoding="utf-8").write(json.dumps(e, default=str) + "\n"))
    p = _write_cfg(tmp_path)
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    cfg["model"] = {"arch": "transformer", "num_layers": 2, "num_heads": 4, "hidden_size": 16, "ff_size": 32,
                    "dropout": 0.2}
    cfg["train"]["lr_schedule"] = {"type": "plateau", "factor": 0.7, "patience": 1, "min_lr": 1e-4,
                                   "stop_below_min_lr": True}
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    T.main(["--config", str(p), "--exp-id", "full"])
    T.main(["--config", str(p), "--exp-id", "split", "--max-steps", "4"])
    T.main(["--config", str(p), "--exp-id", "split", "--resume"])
    a, b = _ck(tmp_path / "exp/full/last.pt"), _ck(tmp_path / "exp/split/last.pt")
    assert a["state"]["step"] == b["state"]["step"]
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    assert "sacre_raw_bleu4" in a["state"]["history"][-1]["dev"]


def test_emb_scale_option():
    a, b = _model(), _model(emb_scale=True)
    b.load_state_dict(a.state_dict())
    src = torch.tensor([[3, 4]]); sl = torch.tensor([2]); tgt = torch.tensor([[1, 3]])
    assert b._esc == pytest.approx(32 ** 0.5) and a._esc == 1.0
    assert not torch.allclose(a(src, sl, tgt), b(src, sl, tgt))
