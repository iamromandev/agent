"""The export model: a session as plain values in which every string has already been through the redactor.

Nothing here keeps image bytes, and a redaction that fails aborts the build (`RedactionFailed`), so a renderer never
sees an unredacted text."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Literal

from sdk.guardrails.setup import Guardrails

from engine.compaction import STOP_NOTE_PREFIX
from engine.session.store import SessionInfo
from engine.session.timeline import CompactionEntry, MessageEntry, ModelEntry, Timeline
from engine.usage import ModelUsage

Redact = Callable[[str], str]  # raises on failure
INVALID_ARGUMENTS = "__invalid__"


class RedactionFailed(Exception):
    """A text could not be redacted. The message never holds any of the text."""


def guard_redact(guard: Guardrails) -> Redact:
    """The guard's redactor as a `Redact`: any exception becomes `RedactionFailed` (fail closed; the error text could
    quote the text being redacted, so it is dropped)."""

    def redact(text: str) -> str:
        try:
            return guard.redactor.redact(text)[0]
        except Exception:
            raise RedactionFailed("redaction failed") from None

    return redact


@dataclass(frozen=True)
class ImageRef:
    name: str
    format: str
    bytes: int


@dataclass(frozen=True)
class ExportCall:
    id: str
    name: str
    arguments: object  # redacted recursively; the raw text when the model's arguments were not a JSON object
    has_result: bool  # False when no tool message answers it (an interrupted turn)


@dataclass(frozen=True)
class ExportMessage:
    kind: Literal["user", "assistant", "tool", "hook_note", "compaction", "model"]
    content: str = ""
    images: tuple[ImageRef, ...] = ()
    tool_calls: tuple[ExportCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None
    label: str | None = None
    summary: str | None = None
    pruned: int | None = None
    summarized: int | None = None
    model: str | None = None
    window: int | None = None


@dataclass(frozen=True)
class ExportDocument:
    id: str
    title: str
    workspace: str
    created_at: str
    updated_at: str
    models: tuple[str, ...]
    unrecorded_usage: bool
    usage: Mapping[str, ModelUsage]  # by model; the names are redacted
    messages: tuple[ExportMessage, ...]
    skipped: int


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _deep(value: object, redact: Redact) -> object:
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        out: dict[str, object] = {}
        for k, v in value.items():
            base = key = redact(str(k))
            n = 2
            while key in out:  # keys that redact alike stay apart
                key = f"{base} ({n})"
                n += 1
            out[key] = _deep(v, redact)
        return out
    if isinstance(value, (list, tuple)):
        return [_deep(v, redact) for v in value]
    return value


def _arguments(arguments: dict[str, object], redact: Redact) -> object:
    raw = arguments.get(INVALID_ARGUMENTS)
    if len(arguments) == 1 and isinstance(raw, str):
        return redact(raw)
    leafwise = _deep(arguments, redact)
    # A second pass over the whole text: `"password": "x"` and `aws_secret_access_key` need their key next to the value.
    text = redact(json.dumps(leafwise, ensure_ascii=False, allow_nan=False))
    try:
        return json.loads(text)
    except ValueError:
        return text


def pair_results(messages: Sequence[ExportMessage]) -> dict[tuple[int, int], int]:
    """(message index, call index) -> index of the tool message that answers that call. Results follow their assistant
    message directly, so a call takes the next unconsumed tool message with its id before anything else is said; ids
    that repeat across turns (`call_0`) therefore pair correctly, and an interrupted call stays without a result."""
    pairs: dict[tuple[int, int], int] = {}
    pending: dict[str, deque[tuple[int, int]]] = {}
    for i, m in enumerate(messages):
        if m.kind == "tool":
            waiting = pending.get(m.tool_call_id) if m.tool_call_id else None
            if waiting:
                pairs[waiting.popleft()] = i
        elif m.kind != "model":  # a model marker can sit between a call and its result
            pending = {}
            for j, c in enumerate(m.tool_calls):
                pending.setdefault(c.id, deque()).append((i, j))
    return pairs


def build_document(
    info: SessionInfo, timeline: Timeline, unrecorded: bool, redact: Redact, workspace: str = ""
) -> ExportDocument:
    messages: list[ExportMessage] = []
    for entry in timeline.entries:
        if isinstance(entry, CompactionEntry):
            messages.append(
                ExportMessage(
                    "compaction", redact(entry.summary), pruned=entry.pruned, summarized=entry.summarized
                )
            )
        elif isinstance(entry, ModelEntry):
            messages.append(ExportMessage("model", model=redact(entry.model), window=entry.window))
        else:
            messages.append(_message(entry, redact))
    usage: dict[str, ModelUsage] = {}
    for name, used in timeline.usage.by_model:
        key = redact(name)
        usage[key] = usage[key].merged(used) if key in usage else used
    pairs = pair_results(messages)
    for i, m in enumerate(messages):
        if m.tool_calls:
            calls = tuple(replace(c, has_result=(i, j) in pairs) for j, c in enumerate(m.tool_calls))
            messages[i] = replace(m, tool_calls=calls)
    return ExportDocument(
        id=info.id,
        title=redact(info.title),
        workspace=redact(workspace),
        created_at=_iso(info.created_at),
        updated_at=_iso(info.updated_at),
        models=tuple(dict.fromkeys(redact(m) for m in timeline.models)),
        unrecorded_usage=unrecorded,
        usage=usage,
        messages=tuple(messages),
        skipped=timeline.skipped,
    )


def _message(entry: MessageEntry, redact: Redact) -> ExportMessage:
    m, meta = entry.message, entry.meta
    images = tuple(ImageRef(redact(i.name), i.format, len(i.data)) for i in m.images)
    if m.role == "tool":
        return ExportMessage(
            "tool",
            redact(m.content),
            images,
            tool_call_id=redact(m.tool_call_id) if m.tool_call_id else None,
            name=redact(m.name) if m.name else None,
            label=redact(meta.label) if meta else None,
            summary=redact(meta.summary) if meta else None,
        )
    if m.role == "assistant":
        calls = tuple(
            ExportCall(redact(c.id), redact(c.name), _arguments(c.arguments, redact), False)
            for c in m.tool_calls
        )
        return ExportMessage("assistant", redact(m.content), images, calls)
    kind: Literal["user", "hook_note"] = "hook_note" if m.content.startswith(STOP_NOTE_PREFIX) else "user"
    content = m.content[len(STOP_NOTE_PREFIX) :] if kind == "hook_note" else m.content
    return ExportMessage(kind, redact(content), images)
