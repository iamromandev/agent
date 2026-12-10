"""`render_json`: the documented v1 schema."""

from __future__ import annotations

import json

from src.export.document import ExportCall, ExportDocument, ExportMessage, ImageRef
from src.export.jsonfmt import render_json
from src.usage import ModelUsage


def sample() -> ExportDocument:
    messages = (
        ExportMessage("user", "q é", images=(ImageRef("a.png", "png", 5),)),
        ExportMessage("assistant", "", tool_calls=(ExportCall("c1", "read", {"path": "a.py"}, True),)),
        ExportMessage("tool", "out", tool_call_id="c1", name="read", label="read a.py", summary="1 line"),
        ExportMessage("hook_note", "n"),
        ExportMessage("compaction", "sum", pruned=1, summarized=2),
        ExportMessage("model", model="m", window=9),
    )
    usage = {"m": ModelUsage(calls=2, input_tokens=10, output_tokens=4)}
    return ExportDocument("id1", "T", "/ws", "c", "u", ("m",), True, usage, messages, 0)


def test_the_json_has_the_documented_keys_and_types() -> None:
    # Bug caught: a key renamed or a type changed breaks consumers; None values or empty lists leak in.
    text = render_json(sample())
    assert "é" in text and text.endswith("\n")
    obj = json.loads(text)
    assert list(obj) == ["export", "session", "messages", "usage"] and obj["export"] == 1
    assert obj["session"] == {
        "id": "id1", "title": "T", "workspace": "/ws", "created_at": "c", "updated_at": "u",
        "models": ["m"], "unrecorded_usage": True,
    }  # fmt: skip
    user, assistant, tool, hook, compaction, model = obj["messages"]
    assert user == {"kind": "user", "content": "q é", "images": [{"name": "a.png", "format": "png", "bytes": 5}]}
    assert assistant["tool_calls"] == [{"id": "c1", "name": "read", "arguments": {"path": "a.py"}, "has_result": True}]
    assert tool == {
        "kind": "tool", "content": "out", "tool_call_id": "c1", "name": "read", "label": "read a.py", "summary": "1 line",
    }  # fmt: skip
    assert hook == {"kind": "hook_note", "content": "n"}
    assert compaction == {"kind": "compaction", "pruned": 1, "summarized": 2, "summary": "sum"}
    assert model == {"kind": "model", "model": "m", "window": 9}
    assert obj["usage"] == {"by_model": {"m": {"input_tokens": 10, "output_tokens": 4, "calls": 2}}}


def test_invalid_arguments_are_the_raw_string() -> None:
    # Bug caught: unparsable arguments are wrapped in an object or dropped.
    message = ExportMessage("assistant", "", tool_calls=(ExportCall("c", "x", "not json{", True),))
    d = ExportDocument("i", "T", "/w", "c", "u", (), False, {}, (message,), 0)
    assert json.loads(render_json(d))["messages"][0]["tool_calls"][0]["arguments"] == "not json{"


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
