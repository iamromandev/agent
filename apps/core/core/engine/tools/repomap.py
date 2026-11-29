"""`repo_map(path?)`: the full outline of the files below a folder of the workspace."""

from __future__ import annotations

from typing import Any, ClassVar

from core.engine.guardrails.setup import guard_of
from core.engine.repomap.map import HEADER, RepoMap, _more

from .base import Prepared, Tool, ToolContext, ToolResult
from .paths import InvalidPath, inside_workspace, invalid_path_result, resolve_path
from .protected import refuse_protected
from .text import TOOL_OUTPUT_LIMIT


class RepoMapTool(Tool):
    name: ClassVar[str] = "repo_map"
    description: ClassVar[str] = (
        "Show the outline (classes, functions, methods, types) of every file in the repo map below a folder, sorted "
        "by path. The system prompt holds only the top-ranked files; use this to see a whole folder. "
        "Default: the workspace."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Folder (or file) of the workspace. Default: the workspace root."}},
    }
    grant_arg: ClassVar[str | None] = "path"

    def __init__(self, repomap: RepoMap) -> None:
        self.repomap = repomap

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        raw = args.get("path") or "."
        try:
            target = resolve_path(ctx, raw)
        except InvalidPath as exc:
            return invalid_path_result(exc)
        if not inside_workspace(target, ctx):
            return ToolResult(f"{raw} is outside the workspace", is_error=True, summary="outside workspace")
        if not target.exists():
            return ToolResult(f"No such file or directory: {raw}", is_error=True, summary="not found")
        if guard_of(ctx).paths.is_protected(target):
            return refuse_protected()
        rel = target.relative_to(ctx.workspace.resolve()).as_posix()
        found = self.repomap.folder("" if rel == "." else rel)
        if found is None:
            return ToolResult("the repo map is still building", is_error=True, summary="building")
        count, blocks = found
        if not count:
            return ToolResult(f"No files of the repo map below {raw}", summary="0 files")
        lines = [HEADER]
        used = len(HEADER)
        shown = 0
        reserve = len(_more(count, hint=False)) + 1
        for block in blocks:  # lazy: the blocks past the limit are never built
            size = sum(len(x) + 1 for x in block)
            if used + size + reserve > TOOL_OUTPUT_LIMIT:
                break
            lines.extend(block)
            used += size
            shown += 1
        if shown < count:
            lines.append(_more(count - shown, hint=False))
        return ToolResult("\n".join(lines), summary=f"{shown} files")
