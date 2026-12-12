from pathlib import Path

import pytest
import torch

from slp.text2gloss.vocab import Vocab
from ui.inference import SEM1Runtime, predict_gloss


@pytest.fixture
def runtime():
    source_vocab = Vocab(["<unk>", "<s>", "</s>", "morgen", "wird", "es", "sonnig", "."])
    target_vocab = Vocab(["<unk>", "<s>", "</s>", "MORGEN", "MEISTENS", "SONNE"])
    return SEM1Runtime(
        model=object(),
        src_vocab=source_vocab,
        tgt_vocab=target_vocab,
        device=torch.device("cpu"),
        checkpoint_path=Path("best.pt"),
        source_max_tokens=50,
    )


def test_predict_gloss_passes_german_directly_through_project_tokenizer(runtime, monkeypatch):
    captured = {}

    def fake_beam_search(model, src_ids, sos_id, eos_id, **kwargs):
        captured.update(src_ids=src_ids, sos_id=sos_id, eos_id=eos_id, kwargs=kwargs)
        return [3, 4, 5]

    monkeypatch.setattr("ui.inference.beam_search", fake_beam_search)
    prediction = predict_gloss(runtime, "morgen wird es sonnig .", beam_width=3, length_penalty=1.0)

    expected_tokens = ("morgen", "wird", "es", "sonnig", ".")
    assert prediction["source_text"] == "morgen wird es sonnig ."
    assert prediction["source_tokens"] == expected_tokens
    assert captured["src_ids"] == runtime.src_vocab.encode(expected_tokens)
    assert captured["kwargs"]["beam_width"] == 3
    assert prediction["gloss_text"] == "MORGEN MEISTENS SONNE"


def test_empty_german_input_is_rejected_before_beam_search(runtime, monkeypatch):
    calls = []
    monkeypatch.setattr("ui.inference.beam_search", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(ValueError, match="Enter a German sentence"):
        predict_gloss(runtime, "   \n  ")
    assert calls == []


def test_german_input_preprocessing_is_still_the_project_tokenizer(runtime, monkeypatch):
    captured = {}

    def fake_beam_search(model, src_ids, sos_id, eos_id, **kwargs):
        captured["src_ids"] = src_ids
        return [3]

    monkeypatch.setattr("ui.inference.beam_search", fake_beam_search)
    prediction = predict_gloss(runtime, "morgen wird es\nsonnig .")
    assert prediction["source_text"] == "morgen wird es sonnig ."
    assert prediction["source_tokens"] == ("morgen", "wird", "es", "sonnig", ".")
    assert captured["src_ids"] == runtime.src_vocab.encode(prediction["source_tokens"])


def test_overlength_german_input_is_rejected_before_inference(runtime, monkeypatch):
    calls = []
    monkeypatch.setattr("ui.inference.beam_search", lambda *args, **kwargs: calls.append(args))
    sentence = " ".join(["morgen"] * 51)
    with pytest.raises(ValueError, match="up to 50 source tokens"):
        predict_gloss(runtime, sentence)
    assert calls == []


def test_streamlit_app_uses_direct_german_inference_and_displays_two_fields():
    root = Path(__file__).parents[1]
    app = (root / "app.py").read_text(encoding="utf-8")
    requirements = (root / "requirements-ui.txt").read_text(encoding="utf-8").lower()

    assert 'page_title="PHOENIX14T German Text-to-Gloss"' in app
    assert "<h1>PHOENIX14T German Text-to-Gloss</h1>" in app
    assert "German sentence</span>" in app
    assert "SEM-1 Transformer</span>" in app
    assert "**Predicted DGS Gloss**" in app
    assert "predict_gloss(\n                        runtime,\n                        sentence," in app
    assert "Argos" not in app
    assert "English" not in app
    assert "argos" not in requirements
    assert not (root / "ui/translation.py").exists()
    assert not (root / "ui/pipeline.py").exists()


def test_streamlit_app_reports_inference_failures():
    app = (Path(__file__).parents[1] / "app.py").read_text(encoding="utf-8")
    assert "except Exception:" in app
    assert "SEM-1 inference failed" in app
    assert "st.error(" in app
