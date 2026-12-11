"""The status bar during a real turn: the phase line replaces `● working`, then goes away."""

from __future__ import annotations

import pytest
from sdk.provider import Done, TextDelta, ToolCall, ToolCallEvent

from cli.tui.widgets.status import StatusBar
from tests.tui.conftest import AppFactory, choose, dialog, settled, type_and_send, until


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
