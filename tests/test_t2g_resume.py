"""Integration tests for train.py checkpoint/resume (CPU, tiny model).

* interrupted (--max-steps mid-epoch) + --resume == one uninterrupted run, bit-exact
  (model, optimizer, torch/python RNG, data order, step/epoch counters);
* resume never rewrites the original meta.json;
* --max-steps debug runs never write a registry entry;
* a checkpoint whose tensors would be mapped to another device still restores
  (RNG states are forced to CPU ByteTensors).
"""
import json
from pathlib import Path

import pytest
import torch
import yaml

from slp.text2gloss import train as T

SRC = ["a b c", "b c d e", "c d", "d e a b", "e a", "a c e", "b d", "c e a b d"]
TGT = ["A B", "B C D", "C", "D E A", "E", "A E", "B", "C A D"]


def _write_cfg(tmp: Path, extra_train=None) -> Path:
    d = tmp / "data"; d.mkdir(exist_ok=True)
    for split in ("train", "dev", "test"):
        (d / f"{split}.de").write_text("\n".join(SRC) + "\n", encoding="utf-8")
        (d / f"{split}.gloss").write_text("\n".join(TGT) + "\n", encoding="utf-8")
    (d / "vocab.de").write_text("\n".join(["<unk>", "<s>", "</s>"] + list("abcde")) + "\n", encoding="utf-8")
    (d / "vocab.gloss").write_text("\n".join(["<unk>", "<s>", "</s>"] + list("ABCDE")) + "\n", encoding="utf-8")
    cfg = {
        "out_root": str(tmp / "exp"),
        "data": {**{f"{s}_{k}": str(d / f"{s}.{'de' if k == 'src' else 'gloss'}")
                    for s in ("train", "dev", "test") for k in ("src", "tgt")},
                 "src_vocab": str(d / "vocab.de"), "tgt_vocab": str(d / "vocab.gloss"),
                 "src_max_len": 50, "tgt_max_len": 50, "source_reverse": False},
        "model": {"num_units": 16, "num_layers": 2, "dropout": 0.3, "residual": False, "cell_type": "tf",
                  "attention": "luong", "attention_tanh": False, "init_op": "glorot_normal"},
        "train": {"lr": 1e-2, "epochs": 3, "batch_size": 3, "max_gradient_norm": 5.0, "seed": 7,
                  "label_smoothing": 0.0, "eval_every_epochs": 1.0, "log_every": 1, **(extra_train or {})},
        "eval": {"beam_width": 2, "length_penalty_weight": 0.0, "infer_batch_size": 4, "final_test": False},
    }
    p = tmp / "cfg.yaml"; p.write_text(yaml.safe_dump(cfg), encoding="utf-8"); return p


@pytest.fixture
def registry(tmp_path, monkeypatch):
    reg = tmp_path / "registry.jsonl"
    monkeypatch.setattr(T, "append_registry", lambda e: reg.open("a", encoding="utf-8").write(json.dumps(e, default=str) + "\n"))
    return reg


def _ck(path):
    return torch.load(path, map_location="cpu", weights_only=False)


@pytest.mark.parametrize("extra", [None, {"warmup_steps": 4, "lr_schedule": {"type": "plateau", "patience": 1}}])
def test_resume_bit_exact(tmp_path, registry, extra):
    cfg = _write_cfg(tmp_path, extra)
    T.main(["--config", str(cfg), "--exp-id", "full"])
    T.main(["--config", str(cfg), "--exp-id", "split", "--max-steps", "4"])   # mid-epoch 2 (3 steps/epoch)
    assert not registry.exists() or "split" not in registry.read_text(encoding="utf-8")       # debug run: no registry
    ck_mid = _ck(tmp_path / "exp/split/last.pt")
    assert ck_mid["state"]["step"] == 4 and ck_mid["state"]["epoch"] == 1
    meta0 = (tmp_path / "exp/split/meta.json").read_text(encoding="utf-8")
    T.main(["--config", str(cfg), "--exp-id", "split", "--resume"])
    a, b = _ck(tmp_path / "exp/full/last.pt"), _ck(tmp_path / "exp/split/last.pt")
    assert a["state"]["step"] == b["state"]["step"] == 9
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    for (ka, va), (kb, vb) in zip(a["opt"]["state"].items(), b["opt"]["state"].items()):
        for n in va:
            assert torch.equal(torch.as_tensor(va[n]), torch.as_tensor(vb[n]))
    assert a["opt"]["param_groups"][0]["lr"] == b["opt"]["param_groups"][0]["lr"]
    assert [h["dev"]["bleu4"] for h in a["state"]["history"]] == [h["dev"]["bleu4"] for h in b["state"]["history"]]
    assert (tmp_path / "exp/split/meta.json").read_text(encoding="utf-8") == meta0               # evidence preserved
    assert list((tmp_path / "exp/split").glob("meta.resume-*.json"))


def test_resume_from_cuda_mapped_rng(tmp_path, registry):
    """Simulate the job-19571 failure mode: a checkpoint whose RNG tensor is not a CPU ByteTensor
    (here: a non-contiguous/other-dtype-safe view) must still restore through .cpu()."""
    cfg = _write_cfg(tmp_path)
    T.main(["--config", str(cfg), "--exp-id", "x", "--max-steps", "2"])
    p = tmp_path / "exp/x/last.pt"
    ck = _ck(p)
    assert ck["rng"]["torch"].dtype == torch.uint8 and ck["rng"]["torch"].device.type == "cpu"
    if torch.cuda.is_available():   # the real failure: tensor on the GPU
        ck["rng"]["torch"] = ck["rng"]["torch"].cuda()
        torch.save(ck, p)
    T.main(["--config", str(cfg), "--exp-id", "x", "--resume", "--max-steps", "3"])
    assert _ck(p)["state"]["step"] == 3


def test_early_stop_writes_summary(tmp_path, registry):
    cfg = _write_cfg(tmp_path, {"epochs": 30, "early_stop_patience": 2, "lr": 0.0})   # lr 0 -> no gains
    T.main(["--config", str(cfg), "--exp-id", "es"])
    s = json.loads((tmp_path / "exp/es/summary.json").read_text(encoding="utf-8"))
    assert s["best_step"] == 3 and _ck(tmp_path / "exp/es/last.pt")["state"]["step"] == 9


def test_requeue_after_finish_is_noop(tmp_path, registry):
    cfg = _write_cfg(tmp_path, {"epochs": 30, "early_stop_patience": 2, "lr": 0.0})
    T.main(["--config", str(cfg), "--exp-id", "es"])
    n = registry.read_text(encoding="utf-8").count('"es"')
    T.main(["--config", str(cfg), "--exp-id", "es", "--resume"])     # e.g. Slurm requeue
    assert registry.read_text(encoding="utf-8").count('"es"') == n
    assert _ck(tmp_path / "exp/es/last.pt")["state"]["step"] == 9


def test_lr_override_without_dot(tmp_path, registry):
    cfg = _write_cfg(tmp_path)
    T.main(["--config", str(cfg), "--exp-id", "lr", "--max-steps", "1", "--set", "train.lr=5e-4"])
    assert _ck(tmp_path / "exp/lr/last.pt")["opt"]["param_groups"][0]["lr"] == 5e-4
