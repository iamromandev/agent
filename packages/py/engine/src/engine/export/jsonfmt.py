"""The JSON export, schema v1 (documented in docs/export.md). Built from the export document only, never from the
session records, so the internal format can change without changing this one."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from engine.export.document import ExportDocument, ExportMessage

EXPORT_VERSION = 1


def _keep(obj: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in obj.items() if v is not None and v != ()}


def _message(m: ExportMessage) -> dict[str, Any]:
    images = [{"name": i.name, "format": i.format, "bytes": i.bytes} for i in m.images]
    calls = [
        {"id": c.id, "name": c.name, "arguments": c.arguments, "has_result": c.has_result} for c in m.tool_calls
    ]
    if m.kind == "compaction":
        return _keep({"kind": m.kind, "pruned": m.pruned, "summarized": m.summarized, "summary": m.content})
    if m.kind == "model":
        return _keep({"kind": m.kind, "model": m.model, "window": m.window})
    obj: dict[str, Any] = {
        "kind": m.kind,
        "content": m.content,
        "images": images or None,
        "tool_calls": calls or None,
        "tool_call_id": m.tool_call_id,
        "name": m.name,
        "label": m.label,
        "summary": m.summary,
    }
    return _keep(obj)


_ESCAPED = {"Cc", "Cf", "Zl", "Zp", "Co", "Cs", "Cn"}
_NON_ASCII = re.compile(r"[^\x20-\x7e\n]")  # the newlines are the indent's


def _escape(match: re.Match[str]) -> str:
    char = match.group()
    if unicodedata.category(char) not in _ESCAPED:
        return char
    code = ord(char)
    if code > 0xFFFF:
        code -= 0x10000
        return f"\\u{0xD800 + (code >> 10):04x}\\u{0xDC00 + (code & 0x3FF):04x}"
    return f"\\u{code:04x}"


def render_json(doc: ExportDocument) -> str:
    obj = {
        "export": EXPORT_VERSION,
        "session": {
            "id": doc.id,
            "title": doc.title,
            "workspace": doc.workspace,
            "created_at": doc.created_at,
            "updated_at": doc.updated_at,
            "models": list(doc.models),
            "unrecorded_usage": doc.unrecorded_usage,
        },
        "messages": [_message(m) for m in doc.messages],
        "usage": {
            "by_model": {
                name: {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens, "calls": u.calls}
                for name, u in doc.usage.items()
            }
        },
    }
    # ensure_ascii=False keeps letters readable; control, format (bidi), line/paragraph separator, private-use,
    # surrogate and unassigned characters are then written as \\uXXXX, which is still the same JSON string.
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    return _NON_ASCII.sub(_escape, text) + "\n"
