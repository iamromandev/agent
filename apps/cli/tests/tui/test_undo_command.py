"""/undo in the TUI: files, transcript, input box, notices, busy refusal, resumed sessions."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from core.engine.provider.base import Done, TextDelta, ToolCall, ToolCallEvent
from src.tui.app import HELP
from src.tui.widgets.chat_input import ChatInput
from src.tui.widgets.status import StatusBar
from src.tui.widgets.transcript import NoticeEntry

from tests.tui.conftest import AppFactory, choose, dialog, settled, type_and_send, until

SaveSession = Callable[..., Path]
REPLY = [TextDelta("ok"), Done(1, 1)]


def _write(call_id: str, path: str, content: str) -> ToolCallEvent:
    return ToolCallEvent(ToolCall(call_id, "write", {"path": path, "content": content}))


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _box(app) -> str:
    return app.query_one(ChatInput).text


async def _undo(pilot, app) -> None:
    """Submit /undo from an empty box (the previous undo may have put its prompt back)."""
    app.query_one(ChatInput).clear()
    await type_and_send(pilot, "/undo")
    await pilot.pause()


def _left(app, screen) -> Callable[[], bool]:
    return lambda: app.screen is not screen


async def _approve(pilot, app, times: int = 1) -> None:
    for _ in range(times):
        await dialog(pilot)
        screen = app.screen
        await choose(pilot, "once")
        await until(pilot, _left(app, screen))




def _newest(app) -> str:
    info = app.store.latest()
    return info.id if info else ""


@pytest.mark.parametrize("key", ["escape"])
async def test_interrupt_keys_during_an_undo_do_nothing_to_it(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    app = make_app([REPLY])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "hello")
        await settled(app)
        real = app.agent.undo
        seen: list[tuple[bool, bool, bool]] = []

        async def undo_with_a_key(emit):
            app.action_interrupt_turn() if key == "escape" else app.action_interrupt_or_quit()
            seen.append((app.host.turn_active, app.query_one(StatusBar).busy, app.agent.busy))
            return await real(emit)

        monkeypatch.setattr(app.agent, "undo", undo_with_a_key)
        app.host.turn_entered = False  # stale after a turn that Esc cancelled before its first line
        await _undo(pilot, app)

        assert seen == [(True, True, False)]  # the busy guard stayed up through the key
        assert app.is_running
        assert _box(app) == "hello"
        assert not app.host.turn_active and not app.query_one(StatusBar).busy






async def test_help_lists_undo(make_app: AppFactory) -> None:
    assert "/undo undo the last turn" in HELP
    app = make_app()
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/help")
        await pilot.pause()
        assert any("/undo" in n for n in _notices(app))
