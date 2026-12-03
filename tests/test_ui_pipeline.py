from pathlib import Path

import pytest
import torch

from slp.text2gloss.vocab import Vocab
from ui.inference import SEM1Runtime, predict_gloss
from ui.input_utils import validate_english_text
from ui.pipeline import english_to_gloss_pipeline
from ui.translation import TranslationUnavailableError


class FakeTranslator:
    def __init__(self, output="Morgen wird es sonnig.", error=None):
        self.output = output
        self.error = error
        self.calls = []

    def translate(self, text):
        self.calls.append(text)
        if self.error:
            raise self.error
        return self.output


def test_english_validation_accepts_and_normalizes_pasted_lines():
    checked = validate_english_text("It will be sunny\ntomorrow.")
    assert checked.error is None
    assert checked.text == "It will be sunny tomorrow."


def test_english_validation_rejects_empty_and_overlong_text_without_truncating():
    assert validate_english_text("  \n ").error
    text = "x" * 1001
    checked = validate_english_text(text)
    assert checked.error and "1000" in checked.error
    assert checked.text == text


def test_pipeline_passes_only_normalized_german_into_sem1_inference():
    translator = FakeTranslator()
    inference_inputs = []

    def infer_german(text):
        inference_inputs.append(text)
        return {"gloss_text": "MORGEN SONNE"}

    result = english_to_gloss_pipeline("It will be sunny tomorrow.", translator, infer_german)
    assert translator.calls == ["It will be sunny tomorrow."]
    assert inference_inputs == ["morgen wird es sonnig ."]
    assert result["original_english"] == "It will be sunny tomorrow."
    assert result["translated_german"] == inference_inputs[0]
    assert result["prediction"]["gloss_text"] == "MORGEN SONNE"


def test_translation_failures_stop_before_sem1_inference():
    translator = FakeTranslator(error=RuntimeError("offline model error"))
    called = []
    with pytest.raises(TranslationUnavailableError, match="translation failed"):
        english_to_gloss_pipeline("It will rain.", translator, lambda text: called.append(text))
    assert called == []


def test_empty_or_overlength_german_translation_is_rejected_before_inference():
    called = []
    with pytest.raises(TranslationUnavailableError, match="50-token"):
        english_to_gloss_pipeline(
            "It will rain.", FakeTranslator(output=" ".join(["regen"] * 51)),
            lambda text: called.append(text),
        )
    assert called == []


def test_direct_german_sem1_inference_contract_is_preserved(monkeypatch):
    source_vocab = Vocab(["<unk>", "<s>", "</s>", "morgen", "wird", "es", "sonnig", "."])
    target_vocab = Vocab(["<unk>", "<s>", "</s>", "MORGEN", "MEISTENS", "SONNE"])
    runtime = SEM1Runtime(
        model=object(), src_vocab=source_vocab, tgt_vocab=target_vocab,
        device=torch.device("cpu"), checkpoint_path=Path("best.pt"), source_max_tokens=50,
    )
    captured = {}

    def fake_beam_search(model, src_ids, sos_id, eos_id, **kwargs):
        captured.update(src_ids=src_ids, sos_id=sos_id, eos_id=eos_id, kwargs=kwargs)
        return [3, 4, 5]

    monkeypatch.setattr("ui.inference.beam_search", fake_beam_search)
    result = predict_gloss(runtime, "morgen wird es sonnig .", beam_width=3, length_penalty=1.0)
    assert captured["src_ids"] == source_vocab.encode(["morgen", "wird", "es", "sonnig", "."])
    assert captured["sos_id"] == target_vocab.sos_id
    assert captured["eos_id"] == target_vocab.eos_id
    assert captured["kwargs"]["beam_width"] == 3
    assert result["gloss_text"] == "MORGEN MEISTENS SONNE"
