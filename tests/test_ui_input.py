from ui.input_utils import validate_source_text


def test_input_validation_uses_project_tokenizer_and_joins_lines():
    checked = validate_source_text("Morgen wird es\nsonnig.")
    assert checked.error is None
    assert checked.text == "Morgen wird es sonnig."
    assert checked.tokens == ("Morgen", "wird", "es", "sonnig.")


def test_empty_and_overlength_input_are_rejected_without_truncation():
    assert validate_source_text("  \n ").error
    sentence = " ".join(f"token{i}" for i in range(51))
    checked = validate_source_text(sentence)
    assert checked.error and "51" in checked.error
    assert len(checked.tokens) == 51


def test_tts_component_is_bound_to_source_text_only():
    from pathlib import Path

    component = Path(__file__).parents[1] / "ui/speech_component/index.html"
    speech_api = (Path(__file__).parents[1] / "ui/speech.py").read_text(encoding="utf-8")
    html = component.read_text(encoding="utf-8")
    assert "source_text=source_text" in speech_api
    assert "gloss=" not in speech_api
    speech_calls = [line.strip() for line in html.splitlines() if "SpeechSynthesisUtterance(" in line]
    assert speech_calls == ["const utterance = new SpeechSynthesisUtterance(sourceText);"]
    assert 'utterance.lang = args.language || "de-DE"' in html
    assert 'recognition.lang = args.language || "de-DE"' in html
    assert '/^de([_-]|$)/i' in html
    assert "English" not in html
