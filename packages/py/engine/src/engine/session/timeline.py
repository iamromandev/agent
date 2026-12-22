"""The whole conversation of a session file, for an export: every message (also those a compaction folded into a
summary), the compaction and model markers, with `/undo` applied. It follows `SessionStore._replay` record by
record (the same validation, the same undo marks), so the two cannot disagree about which messages exist."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from sdk.provider import Message

from engine.session.records import RecordError, ToolMeta, message_from_obj
from engine.usage import UsageAccumulator, UsageTotals, usage_from_obj


@dataclass(frozen=True)
class MessageEntry:
    message: Message
    meta: ToolMeta | None


@dataclass(frozen=True)
class CompactionEntry:
    pruned: int
    summarized: int
    before: int | None
    after: int | None
    summary: str  # the text the model got in place of the folded messages, "" when there is none


@dataclass(frozen=True)
class ModelEntry:
    model: str
    window: int


Entry = MessageEntry | CompactionEntry | ModelEntry


@dataclass(frozen=True)
class Timeline:
    entries: tuple[Entry, ...]
    usage: UsageTotals
    models: tuple[str, ...]  # distinct, in order of first appearance: model records, then usage records
    skipped: int  # complete-but-invalid records (a cut last line is not counted)


def _size(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


MAX_ARGUMENT_DEPTH = 64  # a tool call's arguments nested deeper than this are a bad record, not a stack overflow


def _check_arguments(message: Message) -> None:
    """Raise `RecordError` when a tool call's arguments are nested too deep or hold NaN/Infinity (iterative walk)."""
    for call in message.tool_calls:
        stack: list[tuple[object, int]] = [(call.arguments, 1)]
        while stack:
            value, depth = stack.pop()
            if isinstance(value, float) and not math.isfinite(value):
                raise RecordError("tool call arguments hold a number that is not finite")
            if isinstance(value, (dict, list)):
                if depth > MAX_ARGUMENT_DEPTH:
                    raise RecordError("tool call arguments are nested too deep")
                children = value.values() if isinstance(value, dict) else value
                stack.extend((child, depth + 1) for child in children)


def _summary_text(embedded: list[Message]) -> str:
    from engine.compaction import SUMMARY_PREFIX  # local: compaction imports the session records

    if embedded and embedded[0].role == "user" and embedded[0].content.startswith(SUMMARY_PREFIX):
        return embedded[0].content[len(SUMMARY_PREFIX) :]
    return ""


def replay_timeline(data: bytes) -> Timeline:
    complete = data[: data.rfind(b"\n")]  # drops a cut last line, if there is one
    entries: list[Entry] = []
    length = 0  # what `len(history)` is in `_replay`
    marks: dict[int, int] = {0: 0}  # history length -> entries length at that point
    usage = UsageAccumulator()
    skipped = 0
    for line in complete.split(b"\n")[1:]:  # the first line is the header
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            kind = obj.get("type") if isinstance(obj, dict) else None
            if kind == "message":
                message, meta = message_from_obj(obj)
                _check_arguments(message)
                entries.append(MessageEntry(message, meta))
                length += 1
                marks[length] = len(entries)
            elif kind == "compaction":
                raw, pruned, summarized = obj.get("history"), _size(obj.get("pruned")), _size(obj.get("summarized"))
                if not isinstance(raw, list) or pruned is None or summarized is None:
                    raise RecordError("bad compaction record")
                embedded = [message_from_obj(entry, embedded=True)[0] for entry in raw]
                entries.append(
                    CompactionEntry(
                        pruned, summarized, _size(obj.get("before")), _size(obj.get("after")), _summary_text(embedded)
                    )
                )
                length = len(embedded)
                marks = {length: len(entries)}
            elif kind == "model":
                name, window = obj.get("model"), _size(obj.get("window"))
                if not isinstance(name, str) or window is None:
                    raise RecordError("bad model record")
                entries.append(ModelEntry(name, window))
                marks[length] = len(entries)  # an undo back to here keeps the marker
            elif kind == "usage":
                usage.add(usage_from_obj(obj))
            elif kind == "undo":
                keep = _size(obj.get("keep"))
                if keep is None or keep not in marks:
                    raise RecordError("bad undo record")
                del entries[marks[keep] :]
                length = keep
                marks = {n: size for n, size in marks.items() if n <= keep}
            elif kind == "redo":
                raw = obj.get("messages")
                if not isinstance(raw, list):
                    raise RecordError("bad redo record")
                parsed = [message_from_obj(entry, embedded=True) for entry in raw]  # all or none
                for message, _ in parsed:
                    _check_arguments(message)
                for message, meta in parsed:
                    entries.append(MessageEntry(message, meta))
                    length += 1
                    marks[length] = len(entries)
            elif kind is None:
                raise RecordError("record without a type")
        except (ValueError, TypeError, AttributeError, RecursionError):  # bad JSON or UTF-8, RecordError
            skipped += 1
    totals = usage.totals()
    names = [e.model for e in entries if isinstance(e, ModelEntry)] + [name for name, _ in totals.by_model]
    return Timeline(tuple(entries), totals, tuple(dict.fromkeys(names)), skipped)
