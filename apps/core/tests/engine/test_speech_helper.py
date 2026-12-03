"""The speech helper's pure parts (it never runs here: the engine is an optional extra)."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from types import ModuleType

from core.engine.media import SPEECH_HELPER


def load_helper() -> ModuleType:
    assert SPEECH_HELPER is not None
    spec = importlib.util.spec_from_file_location("speech_helper_under_test", SPEECH_HELPER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class Token:
    text: str
    phonemes: str | None
    whitespace: str = " "








def test_silent_symbols_with_empty_phonemes_are_not_skipped() -> None:
    assert load_helper().skipped_words([Token("$", ""), Token("#", "")], "❓") == []










