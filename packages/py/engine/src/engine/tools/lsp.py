"""`lsp(action, path, symbol, line?)`: where a symbol is defined or used, asked of the run's language servers."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, ClassVar, Literal

from sdk.guardrails.setup import guard_of
from sdk.text import escape_display
from sdk.tools.base import Prepared, Tool, ToolContext, ToolResult
from sdk.tools.paths import InvalidPath, inside_workspace, invalid_path_result, resolve_path
from sdk.tools.protected import NotRegular, ProtectedFile, as_text, open_checked, refuse_protected

from engine.events import Notice
from engine.lsp.hub import LspHub
from engine.lsp.navigate import locate_symbol, parse_locations, parse_symbols, render

ACTIONS: dict[str, tuple[Literal["def", "refs", "symbols"], str]] = {
    "definition": ("def", "textDocument/definition"),
    "references": ("refs", "textDocument/references"),
    "symbols": ("symbols", "workspace/symbol"),
}
MAX_QUERY = 200
SOURCE_LIMIT = 2 * 1024 * 1024  # a file sent to a server: as for the post-edit diagnostics


class LspTool(Tool):
    name: ClassVar[str] = "lsp"
    description: ClassVar[str] = (
        "Ask the language servers about code. definition / references: where a symbol is defined or used; give the "
        "file `path`, the `symbol` name (a whole word, matched literally in the file as it is on disk) and, when the "
        "name occurs on several lines, the 1-based `line` you mean (else the first occurrence is used). symbols: "
        "search the workspace's symbols by `query` (1-200 characters; servers match fuzzily or by prefix). The answer "
        "lists `path:line:column` with the source line (or the symbol's kind and name). Needs a language server for "
        "the file type (see /lsp)."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": list(ACTIONS), "description": "definition, references or symbols."},
            "path": {"type": "string", "description": "definition/references: file of the workspace that contains the symbol."},
            "symbol": {"type": "string", "description": "definition/references: the symbol's name, as written in the file."},
            "line": {"type": "integer", "description": "definition/references: 1-based line, when the name occurs more than once."},
            "query": {"type": "string", "description": "symbols: the text to search symbol names for."},
        },
        "required": ["action"],
    }
    grant_arg: ClassVar[str | None] = "action"

    def __init__(self, hub: LspHub) -> None:
        self.hub = hub

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        action = args.get("action")
        invalid = ToolResult("invalid arguments", is_error=True, summary="invalid")
        if action not in ACTIONS:
            return invalid
        short, method = ACTIONS[action]
        notify = ctx.notify

        def warn(text: str) -> None:
            if notify is not None:
                notify(Notice("warn", text))

        guard = guard_of(ctx)
        if action == "symbols":
            query = args.get("query")
            if not isinstance(query, str) or not 1 <= len(query := query.strip()) <= MAX_QUERY:
                return invalid
            answer = await self.hub.navigate(short, None, None, method, {"query": query}, warn)
            if isinstance(answer, str):
                return ToolResult(answer, is_error=True, summary="no server")
            server, raw_result = answer
            locs, skipped = parse_symbols(raw_result, ctx.workspace, guard)
            if not locs and not skipped:
                return ToolResult("no symbols found", summary="0 symbols")
            output = await asyncio.to_thread(render, str(server), locs, skipped, [], ctx.workspace, guard, noun="symbols")
            return ToolResult(output, summary=f"{len(locs)} symbol{'' if len(locs) == 1 else 's'}")
        raw, symbol, line = args.get("path"), args.get("symbol"), args.get("line")
        if not isinstance(raw, str) or not isinstance(symbol, str) or not symbol.strip() or len(symbol) > MAX_QUERY:
            return invalid
        if line is not None and (not isinstance(line, int) or isinstance(line, bool) or line < 1):
            return invalid
        try:
            path = resolve_path(ctx, raw)
        except InvalidPath as exc:
            return invalid_path_result(exc)
        if not inside_workspace(path, ctx):
            return ToolResult(f"{escape_display(raw)} is outside the workspace", is_error=True, summary="outside workspace")
        if guard.paths.is_protected(path):
            return refuse_protected()
        text = await asyncio.to_thread(_read, path, raw, ctx)
        if isinstance(text, ToolResult):
            return text
        found = locate_symbol(text, symbol, line, escape_display(raw))
        if isinstance(found, str):
            return ToolResult(found, is_error=True, summary="not found")
        row, char, also = found
        params: dict[str, object] = {"textDocument": {"uri": path.resolve().as_uri()}, "position": {"line": row, "character": char}}
        if action == "references":
            params["context"] = {"includeDeclaration": True}
        answer = await self.hub.navigate(short, path.resolve(), text, method, params, warn)
        if isinstance(answer, str):
            return ToolResult(answer, is_error=True, summary="no server")
        server, raw_result = answer
        locs, skipped = parse_locations(raw_result, ctx.workspace, guard)
        if not locs and not skipped:
            return ToolResult(f"no {action} found", summary="0 locations")
        output = await asyncio.to_thread(render, str(server), locs, skipped, also, ctx.workspace, guard)
        return ToolResult(output, summary=f"{len(locs)} location{'' if len(locs) == 1 else 's'}")


def _read(path: Path, raw: str, ctx: ToolContext) -> str | ToolResult:
    if not path.exists():
        return ToolResult(f"No such file: {raw}", is_error=True, summary="not found")
    try:
        handle, binary = as_text(open_checked(path, ctx))
        with handle:
            if binary:
                return ToolResult(f"{raw} is binary or not UTF-8", is_error=True, summary="binary")
            data = handle.read(SOURCE_LIMIT + 1)
            if len(data) > SOURCE_LIMIT:
                return ToolResult(f"{raw} is too large (over 2 MiB)", is_error=True, summary="too large")
            return data
    except ProtectedFile:
        return refuse_protected()
    except NotRegular:
        return ToolResult(f"{raw} is not a regular file", is_error=True, summary="not a regular file")
    except UnicodeDecodeError:
        return ToolResult(f"{raw} is binary or not UTF-8", is_error=True, summary="binary")
    except OSError as exc:
        return ToolResult(f"Cannot read {raw}: {exc.strerror or exc}", is_error=True, summary="unreadable")
