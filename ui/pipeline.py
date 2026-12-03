"""English input → local German translation → unchanged SEM-1 German inference."""
from __future__ import annotations

from typing import Any, Callable

from .input_utils import validate_english_text
from .translation import Translator, translate_and_prepare


def english_to_gloss_pipeline(english_text: str, translator: Translator,
                              infer_german: Callable[[str], dict[str, Any]]) -> dict[str, Any]:
    """Translate input, then pass only SEM-1-normalized German to the inference callback."""
    checked = validate_english_text(english_text)
    if checked.error:
        raise ValueError(checked.error)
    raw_german, german_for_model = translate_and_prepare(checked.text, translator)
    prediction = infer_german(german_for_model)
    return {
        "original_english": checked.text,
        "translated_german": german_for_model,
        "raw_german_translation": raw_german,
        "prediction": prediction,
    }
