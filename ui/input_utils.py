"""Input normalization and validation shared by the UI and its tests."""
from __future__ import annotations

from dataclasses import dataclass

from slp.text2gloss.data import tokenize


@dataclass(frozen=True)
class InputCheck:
    text: str
    tokens: tuple[str, ...]
    error: str | None = None


def validate_source_text(raw_text: str, max_tokens: int = 50) -> InputCheck:
    """Normalize pasted line breaks, then apply the project's literal-space tokenizer."""
    text = " ".join((raw_text or "").splitlines()).strip()
    tokens = tuple(tokenize(text))
    if not tokens:
        return InputCheck(text, tokens, "Enter a German sentence before generating gloss.")
    if len(tokens) > max_tokens:
        return InputCheck(
            text,
            tokens,
            f"This model accepts up to {max_tokens} source tokens; your input has {len(tokens)}. Shorten it and try again. Nothing was truncated.",
        )
    return InputCheck(text, tokens)
