"""`build_document`: every string redacted, no image bytes, call/result pairing."""

from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sdk.guardrails.redact import Redactor
from sdk.guardrails.setup import Guardrails
from sdk.provider import Image, Message, Role, ToolCall

from engine.export.document import RedactionFailed, build_document, guard_redact
from engine.session.records import ToolMeta
from engine.session.store import SessionInfo
from engine.session.timeline import CompactionEntry, Entry, MessageEntry, ModelEntry, Timeline
from engine.usage import UsageTotals

TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
ENV_SECRET = "Zx9-env-secret-value-1234"
PLACEHOLDER = "[redacted:github-token]"


def redactor() -> Redactor:
    return Redactor({"MY_SECRET": ENV_SECRET})


def redact(text: str) -> str:
    return redactor().redact(text)[0]


def info(title: str = "A title") -> SessionInfo:
    when = datetime(2026, 12, 10, 10, 0, tzinfo=UTC)
    return SessionInfo("01AAAAAAAAAAAAAAAAAAAAAAAA", Path("/x.jsonl"), title, when, when, 1)


def timeline(*entries: Entry, usage: UsageTotals | None = None, models: tuple[str, ...] = ()) -> Timeline:
    return Timeline(tuple(entries), usage or UsageTotals(), models, 0)


def msg(
    role: Role,
    content: str,
    *,
    tool_calls: list[ToolCall] | None = None,
    tool_call_id: str | None = None,
    name: str | None = None,
    images: tuple[Image, ...] = (),
    meta: ToolMeta | None = None,
) -> MessageEntry:
    return MessageEntry(Message(role, content, tool_calls or [], tool_call_id, name, images), meta)


def strings(value: object) -> list[str]:
    """Every string reachable in a document (fields, nested tuples, mappings)."""
    if isinstance(value, str):
        return [value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [s for f in dataclasses.fields(value) for s in strings(getattr(value, f.name))]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in (*strings(k), *strings(v))]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in strings(v)]
    return []


def test_a_secret_in_every_text_field_is_replaced() -> None:
    # Bug caught: one field (title, label, summary, tool argument in a list, compaction summary) skips the redactor.
    call = ToolCall("c1", "bash", {"command": f"echo {TOKEN}", "list": [{"k": TOKEN}], TOKEN: 1})
    tl = timeline(
        msg("user", f"my token {TOKEN}"),
        msg("assistant", f"reply {TOKEN}", tool_calls=[call]),
        msg("tool", f"out {ENV_SECRET}", tool_call_id="c1", name="bash", meta=ToolMeta(f"bash {TOKEN}", f"sum {TOKEN}")),
        CompactionEntry(1, 2, 9, 4, f"summary {TOKEN} {ENV_SECRET}"),
        ModelEntry(f"m-{TOKEN}", 10),
        usage=UsageTotals(),
        models=(f"m-{TOKEN}",),
    )
    doc = build_document(info(f"title {TOKEN}"), tl, False, redact)
    blob = json.dumps(strings(doc), ensure_ascii=False)
    assert TOKEN not in blob and ENV_SECRET not in blob
    assert PLACEHOLDER in blob


def test_redacting_twice_changes_nothing_for_every_kind() -> None:
    # Bug caught: a placeholder is nested ([redacted:[redacted:x]]) when text that is already redacted passes again.
    samples = [
        "-----BEGIN PRIVATE KEY-----\nQUJDREVGR0hJSktMTU5PUA==\n-----END PRIVATE KEY-----",
        TOKEN,
        "AKIA" + "ABCDEFGHIJKLMNOP",
        "xoxb-1234567890-abcdefghij",
        "sk-ant-" + "a" * 30,
        "sk-" + "b" * 30,
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.c2lnbmF0dXJl",
        "aws_secret_access_key = " + "c" * 40,
        'password = "hunter2hunter2"',
        f"env {ENV_SECRET}",
    ]
    r = redactor()
    for sample in samples:
        once = r.redact(sample)[0]
        assert once != sample, sample
        assert r.redact(once)[0] == once, sample


def test_a_failing_redactor_aborts_and_the_error_holds_no_text(monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: a redaction error is swallowed (text exported unredacted) or leaks the text in its message.
    def boom(self: Redactor, text: str) -> tuple[str, int]:
        raise ValueError(f"cannot handle {text}")

    monkeypatch.setattr(Redactor, "redact", boom)
    with pytest.raises(RedactionFailed) as failed:
        build_document(info(), timeline(msg("user", "topsecretword")), False, guard_redact(Guardrails.off(Path("."))))
    assert "topsecretword" not in str(failed.value)


def test_arguments_are_redacted_in_context_not_only_leaf_by_leaf() -> None:
    # Bug caught: `password` / `aws_secret_access_key` pairs need their key next to the value, which a per-leaf pass lacks.
    args = {
        "password": "hunter2hunter2",
        "aws_secret_access_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        "command": "login --password=hunter3hunter3",
        "nested": {"password": "hunter4hunter4"},
    }
    tl = timeline(msg("user", "q"), msg("assistant", "", tool_calls=[ToolCall("c", "bash", args)]))
    doc = build_document(info(), tl, False, redact)
    out = json.dumps(doc.messages[1].tool_calls[0].arguments)
    for leaked in ("hunter2hunter2", "wJalrXUtnFEMI", "hunter3hunter3", "hunter4hunter4"):
        assert leaked not in out
    assert isinstance(doc.messages[1].tool_calls[0].arguments, dict)


def test_arguments_that_stop_parsing_after_redaction_become_the_redacted_text() -> None:
    # Bug caught: a redaction that breaks the JSON crashes the build or drops the arguments.
    def breaking(text: str) -> str:
        return text.replace('"k": "v"', '"k": "v') if text.startswith("{") else text

    tl = timeline(msg("user", "q"), msg("assistant", "", tool_calls=[ToolCall("c", "x", {"k": "v"})]))
    arguments = build_document(info(), tl, False, breaking).messages[1].tool_calls[0].arguments
    assert isinstance(arguments, str) and "k" in arguments


def test_argument_keys_that_redact_alike_are_kept_apart() -> None:
    # Bug caught: two secret keys become one placeholder key and one argument vanishes.
    other = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4J3i2"
    tl = timeline(msg("user", "q"), msg("assistant", "", tool_calls=[ToolCall("c", "x", {TOKEN: 1, other: 2})]))
    arguments = build_document(info(), tl, False, redact).messages[1].tool_calls[0].arguments
    assert isinstance(arguments, dict) and sorted(arguments.values()) == [1, 2]
