"""Every string field of a session reaches neither renderer unredacted, whatever kind of secret or odd text it holds."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from sdk.guardrails.redact import Redactor
from sdk.provider import Image, Message, Role, ToolCall

from engine.compaction import STOP_NOTE_PREFIX
from engine.export.document import build_document
from engine.export.jsonfmt import render_json
from engine.export.markdown import render_markdown
from engine.session.records import ToolMeta
from engine.session.store import SessionInfo
from engine.session.timeline import CompactionEntry, Entry, MessageEntry, ModelEntry, Timeline
from engine.usage import UsageRecord, UsageTotals

TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
PASSWORD = "hunter2hunter2"
PAYLOADS = {
    "token": (f"x {TOKEN} y", TOKEN),
    "password": (f"password={PASSWORD}", PASSWORD),
    "bearer": ("curl -H 'Authorization: Bearer s3cr3t0123456789abcdef'", "s3cr3t0123456789abcdef"),
    "url": ("DATABASE_URL=postgres://app:s3cr3tpw@db/app", "s3cr3tpw"),
    "param": ("GET /cb?access_token=abcdefgh12345678&state=1", "abcdefgh12345678"),
    "apikey": ("curl -H 'X-Api-Key: zyxwvuts87654321'", "zyxwvuts87654321"),
    "cookie": ("Cookie: sid=qwertyui12345678; theme=dark", "qwertyui12345678"),
    "surrogate": ("a\ud800b", "\ud800"),
}


def _m(
    role: Role,
    text: str,
    *,
    tool_calls: list[ToolCall] | None = None,
    tool_call_id: str | None = None,
    name: str | None = None,
    images: tuple[Image, ...] = (),
    meta: ToolMeta | None = None,
) -> MessageEntry:
    return MessageEntry(Message(role, text, tool_calls or [], tool_call_id, name, images), meta)


Build = Callable[[str], tuple[str, str, tuple[Entry, ...], tuple[str, ...], UsageTotals]]
# field -> (title, workspace, entries, models, usage) with `p` planted in that one field
FIELDS: dict[str, Build] = {
    "title": lambda p: (p, "", (_m("user", "q"),), (), UsageTotals()),
    "workspace": lambda p: ("t", p, (_m("user", "q"),), (), UsageTotals()),
    "model-list": lambda p: ("t", "", (_m("user", "q"),), (p,), UsageTotals()),
    "model-entry": lambda p: ("t", "", (_m("user", "q"), ModelEntry(p, 5)), (), UsageTotals()),
    "usage-model": lambda p: ("t", "", (_m("user", "q"),), (), UsageTotals().add(UsageRecord(p, 5, 5, 1, False, "t"))),
    "call-id": lambda p: ("t", "", (_m("user", "q"), _m("assistant", "", tool_calls=[ToolCall(p, "x", {})])), (), UsageTotals()),
    "call-name": lambda p: ("t", "", (_m("user", "q"), _m("assistant", "", tool_calls=[ToolCall("c", p, {})])), (), UsageTotals()),
    "arg-key": lambda p: ("t", "", (_m("user", "q"), _m("assistant", "", tool_calls=[ToolCall("c", "x", {p: 1})])), (), UsageTotals()),
    "arg-nested": lambda p: ("t", "", (_m("user", "q"), _m("assistant", "", tool_calls=[ToolCall("c", "x", {"a": [{"b": p}]})])), (), UsageTotals()),
    "tool-call-id": lambda p: ("t", "", (_m("user", "q"), _m("tool", "r", tool_call_id=p, name="x")), (), UsageTotals()),
    "tool-name": lambda p: ("t", "", (_m("user", "q"), _m("tool", "r", tool_call_id="c", name=p)), (), UsageTotals()),
    "label": lambda p: ("t", "", (_m("user", "q"), _m("tool", "r", tool_call_id="c", name="x", meta=ToolMeta(p, "s"))), (), UsageTotals()),
    "summary": lambda p: ("t", "", (_m("user", "q"), _m("tool", "r", tool_call_id="c", name="x", meta=ToolMeta("l", p))), (), UsageTotals()),
    "image-name": lambda p: ("t", "", (_m("user", "q", images=(Image("png", b"x", p),)),), (), UsageTotals()),
    "hook-note": lambda p: ("t", "", (_m("user", STOP_NOTE_PREFIX + p),), (), UsageTotals()),
    "compaction": lambda p: ("t", "", (_m("user", "q"), CompactionEntry(1, 1, None, None, p)), (), UsageTotals()),
    "user": lambda p: ("t", "", (_m("user", p),), (), UsageTotals()),
    "assistant": lambda p: ("t", "", (_m("user", "q"), _m("assistant", p)), (), UsageTotals()),
    "tool-content": lambda p: ("t", "", (_m("user", "q"), _m("tool", p, tool_call_id="c", name="x")), (), UsageTotals()),
}


def test_a_secret_planted_in_any_field_or_argument_pair_is_in_neither_output() -> None:
    # Bug caught: one string field (or one kind of secret in it) skips the redactor in one of the two formats.
    when = datetime(2026, 12, 10, tzinfo=UTC)
    redactor = Redactor({})
    failures = []
    for payload, (planted, needle) in PAYLOADS.items():
        for field, build in FIELDS.items():
            title, workspace, entries, models, usage = build(planted)
            info = SessionInfo("01AAAAAAAAAAAAAAAAAAAAAAAA", Path("/x.jsonl"), title, when, when, 1)
            doc = build_document(info, Timeline(entries, usage, models, 0), False, lambda t: redactor.redact(t)[0], workspace)
            failures += [(field, payload, fmt) for fmt, text in (("md", render_markdown(doc)), ("json", render_json(doc))) if needle in text]
    assert not failures, failures
    # the value under a `password` key is redacted even when the key does not share its string
    args = {"password": PASSWORD, "deep": {"aws_secret_access_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"}}
    when = datetime(2026, 12, 10, tzinfo=UTC)
    info = SessionInfo("01AAAAAAAAAAAAAAAAAAAAAAAA", Path("/x.jsonl"), "t", when, when, 1)
    entries = (_m("user", "q"), _m("assistant", "", tool_calls=[ToolCall("c", "bash", args)]))
    redactor = Redactor({})
    doc = build_document(info, Timeline(entries, UsageTotals(), (), 0), False, lambda t: redactor.redact(t)[0])
    for text in (render_markdown(doc), render_json(doc)):
        assert PASSWORD not in text and "wJalrXUtnFEMI" not in text
    assert json.loads(render_json(doc))["messages"][1]["tool_calls"][0]["arguments"]["password"].startswith("[redacted")
