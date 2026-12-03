from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import pytest
from core.engine.tools.base import Prepared, Tool, ToolContext, ToolResult
from core.engine.tools.fs import EditTool, WriteTool


async def _prepare(tool: Tool, ctx: ToolContext, **args: Any) -> Prepared | ToolResult:
    return await tool.prepare(dict(args), ctx)


async def _prepared(tool: Tool, ctx: ToolContext, **args: Any) -> Prepared:
    result = await _prepare(tool, ctx, **args)
    assert isinstance(result, Prepared), result
    return result


async def _refused(tool: Tool, ctx: ToolContext, **args: Any) -> ToolResult:
    result = await _prepare(tool, ctx, **args)
    assert isinstance(result, ToolResult), "a refusal must not produce a Prepared"
    assert result.is_error
    return result


# --- edit (AC13) -----------------------------------------------------------------
















# --- write (AC13) ----------------------------------------------------------------




# --- confinement (AC16, R18, NFR3) -----------------------------------------------


@pytest.fixture(params=["write", "edit"])
def mutate(request: pytest.FixtureRequest) -> Any:
    """Build the same kind of call for either tool; both must be confined alike."""

    def build(path: str) -> tuple[Tool, dict[str, Any]]:
        if request.param == "write":
            return WriteTool(), {"path": path, "content": "PWNED\n"}
        return EditTool(), {"path": path, "old_string": "secret", "new_string": "PWNED"}

    return build


async def _assert_refused(mutate: Any, ctx: ToolContext, path: str) -> None:
    tool, args = mutate(path)
    result = await tool.prepare(args, ctx)
    assert isinstance(result, ToolResult), "refusal must not return a Prepared"
    assert not isinstance(result, Prepared)
    assert result.is_error
    assert result.output == "refused: outside workspace"
    assert result.summary == "refused: outside workspace"




# --- metadata --------------------------------------------------------------------


# --- unresolved workspace (S5) ---------------------------------------------------


# --- odd model input (S6, N2) ----------------------------------------------------










async def test_write_refuses_an_existing_fifo_without_hanging(workspace: Path, ctx: ToolContext) -> None:
    os.mkfifo(workspace / "pipe")

    result = await asyncio.wait_for(_refused(WriteTool(), ctx, path="pipe", content="x"), 2)

    assert result.output == "pipe is not a regular file"




# --- protected paths (guardrails AC7) -------------------------------------------------






# --- the redaction placeholder is never written ---------------------------------------------------------------------






