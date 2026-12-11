"""A PostToolUse hook that rewrites the edited file: the undo log must rehash it, plugins or not."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sdk.guardrails.setup import Guardrails
from sdk.provider import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import ToolContext

from engine.approval import Choice, Decision
from engine.hooks.config import HookEntry
from engine.hooks.runner import ProcessRunner
from engine.hooks.setup import Hooks
from engine.loop import Agent
from engine.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider
from engine.tools import default_tools

ONCE = Decision(Choice.ONCE)
APPEND = "for f in a.py b.py; do grep -q hooked $f || echo hooked >> $f; done"


def call(call_id: str, name: str, **args: Any) -> list[ProviderEvent | Gate]:
    return [ToolCallEvent(ToolCall(call_id, name, args)), Done(10, 5)]


def second_edit(old: str) -> list[ProviderEvent | Gate]:
    return call("c2", "edit", path="a.py", old_string=old, new_string="ciao")


async def check(variant: str, tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir(parents=True)
    (root / "a.py").write_text("print('hi')\n")
    (root / "b.py").write_text("two\n")
    ctx = ToolContext(root.resolve(), 5.0)
    first = (
        call("c1", "multi_edit", edits=[
            {"path": "a.py", "old_string": "hi", "new_string": "bye"},
            {"path": "b.py", "old_string": "two", "new_string": "2"},
        ])
        if variant == "multi_edit"
        else call("c1", "write", path="a.py", content="print('hi')\n")
        if variant == "same_write"
        else call("c1", "edit", path="a.py", old_string="hi", new_string="bye")
    )
    command, timeout = (f"{APPEND}; sleep 5", 0.3) if variant == "hook_timeout" else (APPEND, 5.0)
    runner = ProcessRunner(ctx.workspace, Guardrails.off(ctx.workspace))
    hooks = Hooks([HookEntry("PostToolUse", command, None, timeout, "global")], [], runner, lambda: True, ctx.workspace)
    agent = Agent(
        ScriptedProvider([first, second_edit("hi" if variant == "same_write" else "bye"), [TextDelta("done"), Done(1, 1)]], context_window=100_000),
        default_tools(),
        RecordingApprover([ONCE, ONCE]),
        ctx,
        25,
        today=lambda: date(2026, 11, 14),
        recorder=MemoryRecorder(),
        hooks=hooks,
    )

    await agent.run_turn("go", lambda _event: None)

    second = next(m.content for m in agent.history if m.role == "tool" and m.tool_call_id == "c2")
    assert "changed since" not in second and "ciao" in (root / "a.py").read_text()
    diff = await agent.last_turn_diff()
    assert diff is not None and "a.py" in [item.path for item in diff.items]
    await agent.undo(lambda _event: None)
    assert (root / "a.py").read_text() == "print('hi')\n"
    if variant == "multi_edit":
        assert (root / "b.py").read_text() == "two\n"


async def test_a_hook_that_rewrites_the_file_keeps_undo_diff_and_the_next_edit_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: the undo log keeps the pre-hook hash, so /undo skips the file as changed and the next edit is refused.
    monkeypatch.setenv("SHELL", "/bin/sh")
    for variant in ("edit", "multi_edit", "hook_timeout", "same_write"):
        await check(variant, tmp_path / variant)
