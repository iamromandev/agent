"""The todo module: validation, derivation from the history, the note, and the tool."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from sdk.provider import Message, ToolCall
from sdk.tools.base import ToolContext, ToolResult

from engine.todo import (
    TodoItem,
    current_todos,
)
from engine.tools.todo import TodoTool


def item(content: str = "x", status: str = "pending") -> dict[str, str]:
    return {"content": content, "status": status}


def call_message(call_id: str, args: dict[str, Any], name: str = "todo") -> Message:
    return Message("assistant", "", [ToolCall(call_id, name, args)])


def result_message(call_id: str) -> Message:
    return Message("tool", "ok", tool_call_id=call_id, name="todo")


def _ignores_an_invalid_call() -> None:
    history = [
        call_message("1", {"items": [item("first")]}),
        result_message("1"),
        call_message("2", {"items": [item("bad", "doing")]}),
        result_message("2"),
    ]
    assert current_todos(history, ()) == (TodoItem("first", "pending"),)


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    return ToolContext(workspace=tmp_path, bash_timeout=1.0)


async def run(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    result = await TodoTool().prepare(args, ctx)
    assert isinstance(result, ToolResult)
    return result


async def test_the_tool_reports_the_list_warns_on_two_in_progress_and_refuses_a_bad_one(ctx: ToolContext) -> None:
    # Bug caught: a bad list is stored as is, or the model gets no note when it marks two items in progress, or an
    # invalid call is taken as the current list.
    _ignores_an_invalid_call()
    ok = await run({"items": [item("a", "done"), item("b", "in_progress")]}, ctx)
    two = await run({"items": [item("a", "in_progress"), item("b", "in_progress")]}, ctx)
    refused = [await run(args, ctx) for args in ({"items": [item("a", "doing")]}, {"items": "x"}, {})]

    assert not ok.is_error and ok.output.startswith("Updated: ") and "keep one item in_progress" not in ok.output
    assert not two.is_error and two.output.endswith("Note: keep one item in_progress at a time.")
    assert [r.is_error for r in refused] == [True, True, True] and {r.summary for r in refused} == {"invalid list"}
