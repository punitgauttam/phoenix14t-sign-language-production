"""Our metric port must agree exactly with the authors' original scripts."""
import importlib.util
import random
from pathlib import Path

import pytest

from slp.evaluation.nmt_metrics import compute_bleu, evaluate_lines, rouge_l_tfnmt

TP = Path(__file__).resolve().parents[1] / "third_party"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def orig():
    return (_load("orig_bleu", TP / "tf-nmt-1.2/nmt/scripts/bleu.py"),
            _load("orig_rouge", TP / "tf-nmt-1.2/nmt/scripts/rouge.py"))


def _rand_corpus(seed, n=60):
    rng = random.Random(seed)
    voc = [f"G{i}" for i in range(25)]
    refs, hyps = [], []
    for _ in range(n):
        r = [rng.choice(voc) for _ in range(rng.randint(1, 12))]
        h = [t if rng.random() < 0.6 else rng.choice(voc) for t in r]
        if rng.random() < 0.3:
            h = h[: rng.randint(1, len(h))]
        if rng.random() < 0.2:
            h = h + [rng.choice(voc)]
        refs.append(" ".join(r)); hyps.append(" ".join(h))
    return hyps, refs


@pytest.mark.parametrize("seed", range(5))
def test_bleu_matches_original(orig, seed):
    ob, _ = orig
    hyps, refs = _rand_corpus(seed)
    for n in range(1, 5):
        a = compute_bleu([[r.split(" ")] for r in refs], [h.split(" ") for h in hyps], n)[0]
        b = ob.compute_bleu([[r.split(" ")] for r in refs], [h.split(" ") for h in hyps], n)[0]
        assert a == pytest.approx(b, abs=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_rouge_matches_original(orig, seed):
    _, orr = orig
    hyps, refs = _rand_corpus(seed)
    assert rouge_l_tfnmt(hyps, refs)["rouge_l/f_score"] == pytest.approx(
        orr.rouge(hyps, refs)["rouge_l/f_score"], abs=1e-12)


def test_perfect_and_empty():
    refs = ["A B C D", "E F G H I"]
    m = evaluate_lines(refs, refs)
    assert m["bleu4"] == pytest.approx(100.0)
    assert m["rougeL_tfnmt"] == pytest.approx(100.0, abs=1e-6)
    m2 = evaluate_lines(["X", "Y"], refs)
    assert m2["bleu1"] == 0.0


def test_brevity_penalty():
    # hypothesis is a strict prefix -> precisions 1, BP < 1
    m = evaluate_lines(["A B"], ["A B C D"])
    assert m["prec1"] == pytest.approx(100.0)
    assert m["bleu1"] < 100.0
