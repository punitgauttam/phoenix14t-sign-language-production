"""Browser speech component. It receives source text only, never model gloss output."""
from __future__ import annotations

from pathlib import Path

import streamlit.components.v1 as components

_component = components.declare_component(
    "phoenix_source_speech",
    path=str(Path(__file__).resolve().parent / "speech_component"),
)


def source_speech_controls(source_text: str, language: str = "de-DE", key: str = "source_speech"):
    """Render microphone transcription and TTS controls for the natural-language input only."""
    return _component(source_text=source_text, language=language, key=key, default=None)
