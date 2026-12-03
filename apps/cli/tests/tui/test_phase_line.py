"""The status bar during a real turn: the phase line replaces `● working`, then goes away."""

from __future__ import annotations

from pathlib import Path

import pytest
from core.engine.provider.base import Done, TextDelta, ToolCall, ToolCallEvent
from src.tui.widgets.status import StatusBar
from textual.pilot import Pilot

from tests.tui.conftest import AppFactory, choose, dialog, settled, type_and_send, until


def record_lines(status: StatusBar, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every line the bar drew, in order."""
    drawn: list[str] = []
    original = status.update

    def update(content: str = "", *, layout: bool = True) -> None:
        drawn.append(status.line)
        original(content, layout=layout)

    monkeypatch.setattr(status, "update", update)
    return drawn


def activities(lines: list[str]) -> list[str]:
    """The distinct activity parts (timer cut off), in order of appearance."""
    seen: list[str] = []
    for line in lines:
        part = next((p for p in line.split(" · ") if p.startswith(("●", "◐"))), "")
        step = line.split(" · step ")[-1].split(" · ")[0] if " · step " in line else ""
        text = f"{part} [{step}]" if step else part
        if part == "● working":  # before the first request and between TurnEnded and the end of the worker
            continue
        if part and (not seen or seen[-1] != text):
            seen.append(text)
    return seen


def call(name: str, **args: object) -> list:
    return [ToolCallEvent(ToolCall("c1", name, dict(args))), Done(10, 5)]




async def test_an_approval_dialog_shows_awaiting_approval_then_running(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = make_app([call("write", path="o.txt", content="x"), [TextDelta("ok"), Done(1, 1)]])
    async with app.run_test() as pilot:
        status = app.query_one(StatusBar)
        await type_and_send(pilot, "go")
        await dialog(pilot)
        assert "● awaiting approval: write · step 1/5" in status.line
        await choose(pilot, "once")
        await until(pilot, lambda: not status.busy)






async def test_a_provider_error_clears_the_phase_line(make_app: AppFactory) -> None:
    app = make_app([])  # script exhausted: the provider answers with an error
    async with app.run_test() as pilot:
        status = app.query_one(StatusBar)
        await type_and_send(pilot, "go")
        await settled(app)
        await until(pilot, lambda: not status.busy)
        assert "●" not in status.line






async def test_a_task_child_does_not_change_the_phase_line(
    make_app: AppFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a.txt").write_text("hello\n")
    task = [ToolCallEvent(ToolCall("t1", "task", {"description": "d", "prompt": "p"})), Done(10, 5)]
    child_read = [ToolCallEvent(ToolCall("r1", "read", {"path": "a.txt"})), Done(300, 20)]
    app = make_app([task, child_read, [TextDelta("REPORT"), Done(4, 3)], [TextDelta("ok"), Done(1, 1)]], task=True)
    async with app.run_test() as pilot:
        status = app.query_one(StatusBar)
        drawn = record_lines(status, monkeypatch)
        await type_and_send(pilot, "go")
        await settled(app)
        await until(pilot, lambda: not status.busy)

    assert activities(drawn)[:3] == [
        "● waiting for model [1/5]",
        "● running task [1/5]",
        "● waiting for model [2/5]",
    ]






async def _noop(pilot: Pilot) -> None:
    await pilot.pause()
