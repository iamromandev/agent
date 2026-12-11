"""Markdown for an export document. Text from the session is untrusted: outside a fence it goes through `md_inline`
(or `html_text` inside the one HTML line we write), inside a fence through `fenced`, which writes control characters
out and makes the fence longer than any backtick run in the text."""

from __future__ import annotations

import html
import json
import re

from sdk.images import size_text
from sdk.text import escape_display

from engine.export.document import ExportDocument, ExportMessage, pair_results
from engine.session.records import compaction_notice

NOTE = "> Secrets were redacted on a best-effort basis; this export may still contain sensitive data."
_ODD = re.compile(r"[^\x20-\x7e\n\t]")  # anything `escape_display` might write out, apart from newline and tab
_MARKDOWN = re.compile(r"[\\`*_{}\[\]()#+\-.!|<>&]")
_BACKTICKS = re.compile(r"`+")
_OPENER = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_STRUCTURE = re.compile(r"^(\s*)(#|</?details|</?summary|\*\*You:)", re.IGNORECASE)


def _written(match: re.Match[str]) -> str:
    return escape_display(match.group())


def safe_block(text: str) -> str:
    """`text` with control, bidi and zero-width characters written out; newlines and tabs stay."""
    return _ODD.sub(_written, text)


def md_inline(text: str) -> str:
    """`text` on one line with every character that could start Markdown or HTML structure backslash-escaped."""
    return _MARKDOWN.sub(lambda m: "\\" + m.group(), escape_display(text))


def html_text(text: str) -> str:
    """`text` for the inside of an HTML element we write (a backslash does not escape there)."""
    return html.escape(escape_display(text), quote=True)


def fenced(text: str, info: str = "") -> str:
    body = safe_block(text)
    longest = max((len(run) for run in _BACKTICKS.findall(body)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{info}\n{body}\n{fence}"


def reply(text: str) -> str:
    """An assistant reply as Markdown: control characters written out, a fence the reply left open closed again (same
    character, at least the opener's length) and, outside fences, a line that would start a heading, a `<details>`
    element or our own `**You:**` label made literal with a backslash, so a reply cannot forge the document's structure."""
    out: list[str] = []
    fence: str | None = None
    for line in safe_block(text).split("\n"):
        if fence is None:
            opener = _OPENER.match(line)
            if opener and not (opener.group(1)[0] == "`" and "`" in opener.group(2)):
                fence = opener.group(1)
            else:
                line = _STRUCTURE.sub(lambda m: f"{m.group(1)}\\{m.group(2)}", line)
        elif re.fullmatch(rf" {{0,3}}{re.escape(fence[0])}{{{len(fence)},}}[ \t]*", line):
            fence = None
        out.append(line)
    if fence is not None:
        out.append(fence)
    return "\n".join(out)


def _image_line(name: str, fmt: str, size: int) -> str:
    return md_inline(f"[image {name} ({fmt.upper()}, {size_text(size)})]")


def _tokens(doc: ExportDocument) -> str:
    parts = [
        f"{md_inline(name)}: {u.input_tokens} in / {u.output_tokens} out / {u.calls} calls"
        for name, u in doc.usage.items()
        if u.input_tokens or u.output_tokens
    ]
    return "; ".join(parts) if parts else "unknown"


def render_markdown(doc: ExportDocument) -> str:
    out: list[str] = [f"# {md_inline(doc.title)}", "", NOTE, ""]
    out += [
        f"- **Session:** {md_inline(doc.id)}",
        f"- **Workspace:** {md_inline(doc.workspace)}",
        f"- **Created:** {md_inline(doc.created_at)}",
        f"- **Updated:** {md_inline(doc.updated_at)}",
        f"- **Models:** {', '.join(md_inline(m) for m in doc.models) or 'none'}",
        f"- **Tokens:** {_tokens(doc)}",
    ]
    if doc.unrecorded_usage:
        out.append("- **Note:** some of this session has no usage records")
    pairs = pair_results(doc.messages)
    answered = set(pairs.values())  # tool messages that are written inside their call's block
    turn = 0
    for i, m in enumerate(doc.messages):
        if m.kind == "tool" and i in answered:
            continue
        out.append("")
        if m.kind == "user":
            turn += 1
            out += [f"## Turn {turn}", "", "**You:**", "", fenced(m.content)]
            out += [f"\n{_image_line(i.name, i.format, i.bytes)}" for i in m.images]
        elif m.kind == "assistant":
            if m.content:
                out.append(reply(m.content))
            for j, call in enumerate(m.tool_calls):
                found = pairs.get((i, j))
                result = doc.messages[found] if found is not None else None
                label = (result.label if result else None) or call.name
                out += ["", *_details(label, result.summary if result else None, call.arguments, result, call.has_result)]
        elif m.kind == "tool":
            out += _details(m.label or m.name or "result", m.summary, None, m, True)
        elif m.kind == "hook_note":
            out += ["**Stop hook note:**", "", fenced(m.content)]
        elif m.kind == "compaction":
            notice = compaction_notice(m.pruned or 0, m.summarized or 0)
            out += ["---", "", f"*Compacted: {md_inline(notice)}*"]
            if m.content:
                out += ["", fenced(m.content)]
        elif m.kind == "model":
            out.append(f"*Model: {md_inline(m.model or '')} (window {m.window})*")
    return "\n".join(out) + "\n"


def _details(
    label: str, summary: str | None, arguments: object, result: ExportMessage | None, has_result: bool
) -> list[str]:
    title = f"tool {label}" + (f" ({summary})" if summary else "")
    lines = [f"<details><summary>{html_text(title)}</summary>", ""]
    if arguments is not None:
        lines += ["Arguments:", "", fenced(json.dumps(arguments, ensure_ascii=False, indent=2, allow_nan=False), "json"), ""]
    if result is not None:
        lines += ["Result:", "", fenced(result.content)]
        lines += [f"\n{_image_line(i.name, i.format, i.bytes)}" for i in result.images]
    elif not has_result:
        lines.append("(no result)")
    return [*lines, "", "</details>"]
