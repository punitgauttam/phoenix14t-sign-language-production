"""Offline English→German translation adapter using Argos Translate."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Protocol

from slp.utils.experiment import SCRATCH_ROOT


class Translator(Protocol):
    def translate(self, text: str) -> str: ...


class TranslationUnavailableError(RuntimeError):
    """Raised when the optional Argos runtime or en→de model is not installed."""


def argos_packages_dir() -> Path:
    """Use shared scratch by default, while allowing a site-specific override."""
    value = os.environ.get(
        "ARGOS_PACKAGES_DIR",
        str(Path(os.environ.get("SLP_SCRATCH", str(SCRATCH_ROOT))) / "models/argos-translate/packages"),
    )
    return Path(value).expanduser()


def _prepare_argos_environment() -> None:
    # MiniSBD is bundled with the Argos runtime and avoids external sentence-splitting
    # resources or network access on first inference. Translation is CPU-local.
    os.environ.setdefault("ARGOS_PACKAGES_DIR", str(argos_packages_dir()))
    os.environ.setdefault("ARGOS_CHUNK_TYPE", "MINISBD")
    os.environ.setdefault("ARGOS_DEVICE_TYPE", "cpu")


class ArgosEnglishGermanTranslator:
    """Thin wrapper around an installed offline Argos en→de package."""

    def __init__(self):
        _prepare_argos_environment()
        try:
            import argostranslate.translate as argos_translate
        except ImportError as exc:
            raise TranslationUnavailableError(
                "The optional Argos translation dependency is missing. Install requirements-ui.txt."
            ) from exc
        try:
            self._translation = argos_translate.get_translation_from_codes("en", "de")
        except Exception as exc:
            raise TranslationUnavailableError(
                "The offline English→German model is not installed. Run scripts/install_en_de_translation.py once."
            ) from exc

    def translate(self, text: str) -> str:
        try:
            translated = self._translation.translate(text)
        except Exception as exc:
            raise TranslationUnavailableError(
                "Local English→German translation failed. Try a shorter sentence or check the installed translation model."
            ) from exc
        if not isinstance(translated, str) or not translated.strip():
            raise TranslationUnavailableError("The translation model returned no German text.")
        return translated.strip()


def normalize_german_for_sem1(text: str) -> str:
    """Match SEM-1 source conventions: lowercase and whitespace-separated punctuation."""
    text = " ".join((text or "").splitlines()).lower().strip()
    text = re.sub(r"([.,!?;:])", r" \1", text)
    return re.sub(r"\s+", " ", text).strip()


def translate_and_prepare(english_text: str, translator: Translator,
                          max_german_tokens: int = 50) -> tuple[str, str]:
    """Return (raw German translation, SEM-1-normalized German) or a clear error."""
    from .input_utils import validate_english_text, validate_source_text

    checked = validate_english_text(english_text)
    if checked.error:
        raise ValueError(checked.error)
    try:
        raw_german = translator.translate(checked.text)
    except TranslationUnavailableError:
        raise
    except Exception as exc:
        raise TranslationUnavailableError(
            "English→German translation failed. Check the local translation model and try again."
        ) from exc
    if not isinstance(raw_german, str) or not raw_german.strip():
        raise TranslationUnavailableError("The translation model returned no German text.")
    german = normalize_german_for_sem1(raw_german)
    german_check = validate_source_text(german, max_german_tokens)
    if german_check.error:
        raise TranslationUnavailableError(
            "The German translation exceeds SEM-1's 50-token source limit. Shorten the English sentence and try again."
        )
    return raw_german.strip(), german_check.text
