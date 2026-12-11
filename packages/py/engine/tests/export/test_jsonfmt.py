"""`render_json`: the documented v1 schema."""

from __future__ import annotations

import json

from engine.export.document import ExportCall, ExportDocument, ExportMessage
from engine.export.jsonfmt import render_json


def test_controls_bidi_line_separators_and_lone_surrogates_are_escaped_in_the_text() -> None:
    # Bug caught: raw C1, bidi, U+2028 or a lone surrogate reach the terminal or break line-based tools.
    nasty = "a\x9bb\u202ec\u2028d\u2029e\x7ff\ud800g\ue000h\U000e0041i\U0001f600 é"
    message = ExportMessage("user", nasty)
    d = ExportDocument("i", nasty, "/w", "c", "u", (), False, {}, (message,), 0)
    text = render_json(d)
    for raw in ("\x9b", "\u202e", "\u2028", "\u2029", "\x7f", "\ud800", "\ue000", "\U000e0041"):
        assert raw not in text
    assert "\U0001f600" in text and "é" in text  # printable characters stay readable
    assert "\\u009b" in text and "\\ud800" in text and "\\udb40\\udc41" in text
    assert json.loads(text)["messages"][0]["content"] == nasty


def test_non_finite_numbers_are_refused_not_written() -> None:
    # Bug caught: NaN in arguments makes output that is not valid JSON.
    import pytest

    message = ExportMessage("assistant", "", tool_calls=(ExportCall("c", "x", {"a": float("nan")}, True),))
    d = ExportDocument("i", "T", "/w", "c", "u", (), False, {}, (message,), 0)
    with pytest.raises(ValueError):
        render_json(d)
