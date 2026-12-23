"""/undo in the TUI: files, transcript, input box, notices, busy refusal, resumed sessions."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from engine.testing.daemon import data_home, serve
from engine.testing.fakes import Gate
from sdk.provider import Done, TextDelta, ToolCall, ToolCallEvent

from src.ui.app import HELP, AgentApp
from src.ui.remote import RemotePort
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.status import StatusBar
from src.ui.widgets.transcript import AssistantEntry, NoticeEntry, ToolEntry, UserEntry
from tests.ui.conftest import AppFactory, choose, dialog, reached, settled, type_and_send, until

__all__ = ["data_home", "serve"]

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
    assert "Enter during a turn adds the message to it after the running tool calls (Esc before that puts it back)" in HELP
    assert "/undo undo the last turn" in HELP and "/redo bring back what /undo took" in HELP
    app = make_app()
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/help")
        await pilot.pause()
        assert any("/undo" in n for n in _notices(app))


async def test_redo_brings_the_turn_back_as_one_entry_that_undo_removes_again(make_app: AppFactory) -> None:
    # Bug caught: /redo restoring files but not the transcript, leaving a draft, or the redone turn not being undoable.
    app = make_app([[_write("c1", "a.txt", "one"), Done(1, 1)], REPLY])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await dialog(pilot)
        await choose(pilot, "once")
        await settled(app)
        target = app.agent.ctx.workspace / "a.txt"
        shown = (len(app.query(UserEntry)), len(app.query(ToolEntry)))
        history = list(app.agent.history)

        await _undo(pilot, app)
        assert not target.exists() and len(app.query(UserEntry)) == 0 and _box(app) == "go"
        await app._redo_command()  # the box still holds what /undo put back: it is cleared
        await settled(app)

        assert target.read_text() == "one" and _box(app) == "" and app.agent.history == history
        assert (len(app.query(UserEntry)), len(app.query(ToolEntry))) == shown
        await _undo(pilot, app)
        assert not target.exists() and len(app.query(UserEntry)) == 0 and _box(app) == "go"
        app.query_one(ChatInput).clear()
        for _ in range(2):
            await type_and_send(pilot, "/redo")
            await settled(app)
        assert target.exists() and any("Nothing to redo" in n for n in _notices(app))


async def test_redo_is_refused_while_a_turn_runs(make_app: AppFactory) -> None:
    # Bug caught: /redo rewriting history under a running turn.
    gate = Gate()
    app = make_app([[gate, *REPLY]])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "slow")
        await until(pilot, lambda: gate.reached.is_set())
        app.query_one(ChatInput).load_text("/redo")
        await pilot.press("enter")
        await pilot.pause()

        assert any("busy" in n for n in _notices(app)) and app.host.turn_active
        gate.release.set()
        await settled(app)


async def test_redo_is_refused_in_a_shared_session_and_nothing_is_sent(serve) -> None:
    # Bug caught: /redo in a --shared session reaching the daemon (a wire change) or crashing the remote port.
    served = await serve([REPLY])
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with app.run_test() as pilot:
        port = app.port
        assert isinstance(port, RemotePort)
        await until(pilot, lambda: bool(port.session_id) and not port.switching)
        await type_and_send(pilot, "/redo")
        await pilot.pause()

        assert any("local sessions" in n for n in _notices(app))


async def test_undo_drops_a_steered_turn_whole_and_the_turn_after_it_alone(make_app: AppFactory) -> None:
    # Bug caught: `/undo` removing the transcript from the steered message on (or leaving it), so the next `/undo`
    # takes the wrong entries.
    gate = Gate()
    read = ToolCallEvent(ToolCall("c1", "read", {"path": "a.txt"}))
    app = make_app([[read, gate, Done(1, 1)], REPLY, REPLY], context_window=20_000)

    def shown() -> list[str]:
        return [e.text for e in app.query(UserEntry)]

    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await reached(gate)
        await type_and_send(pilot, "/undo")
        await type_and_send(pilot, "more")
        gate.release.set()
        await settled(app)
        assert any("busy" in n for n in _notices(app))
        await type_and_send(pilot, "after")
        await settled(app)
        assert shown() == ["go", "more", "after"]

        await _undo(pilot, app)
        assert shown() == ["go", "more"] and _box(app) == "after"
        for _ in range(2):
            await _undo(pilot, app)
            assert shown() == [] and not app.query(ToolEntry) and not app.query(AssistantEntry)
            assert _box(app) == "go\nmore" and app.agent.history == []
            await app._redo_command()
            assert shown() == ["go", "more"] and len(app.query(ToolEntry)) == 1 and _box(app) == ""
