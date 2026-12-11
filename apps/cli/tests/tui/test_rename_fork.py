"""/rename and /fork in the app (AC1 to AC12): the notices, the picker, the switch after a fork."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from pathlib import Path

import pytest
from engine.session import SessionStore, sessions_root
from engine.testing.daemon import data_home, serve
from engine.testing.fakes import Gate
from sdk.provider import Done, TextDelta

from cli.tui import StartChoice
from cli.tui.app import AgentApp
from cli.tui.remote import NOT_SHARED
from cli.tui.widgets.chat_input import ChatInput
from cli.tui.widgets.transcript import NoticeEntry
from tests.tui.conftest import AppFactory, chat, reached, settled, type_and_send, until

__all__ = ["data_home", "serve"]

SaveSession = Callable[..., Path]
REPLY = [TextDelta("ok"), Done(1, 1)]


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _has(app, text: str) -> bool:
    return any(text in n for n in _notices(app))


def _sessions() -> list[Path]:
    root = sessions_root(None)
    return sorted(root.rglob("*.jsonl")) if root.exists() else []


async def test_ac2_title_rules_collapse_limit_and_spaces_only(make_app: AppFactory, save_session: SaveSession) -> None:
    """AC2 (R2): whitespace collapses, 200 characters pass and 201 are refused, spaces-only is a bare /rename."""
    save_session(chat("why is test_capture failing", "ok"))
    app = make_app(start=StartChoice("continue"))
    async with app.run_test() as pilot:
        await settled(app)
        await type_and_send(pilot, "/rename    fix   the   bug   ")
        await pilot.pause()
        assert _has(app, 'Renamed this session to "fix the bug"')

        app.query_one(ChatInput).text = "/rename " + "x" * 201  # typed, this is hundreds of key presses
        await pilot.press("enter")
        await pilot.pause()
        assert _has(app, "/rename: a title may have at most 200 characters (got 201)")
        await type_and_send(pilot, "/rename")
        await pilot.pause()
        assert _has(app, 'This session is titled "fix the bug" (usage: /rename <new title>)')

        app.query_one(ChatInput).text = "/rename " + "y" * 200
        await pilot.press("enter")
        await pilot.pause()
        assert _has(app, f'Renamed this session to "{"y" * 200}"')

        await type_and_send(pilot, "/rename    ")
        await pilot.pause()
        assert _has(app, f'This session is titled "{"y" * 200}" (usage: /rename <new title>)')


def _gate_latest(monkeypatch: pytest.MonkeyPatch) -> tuple[threading.Event, threading.Event]:
    """Block `SessionStore.latest` (it runs in a thread) until released, as in test_resume."""
    entered, release = threading.Event(), threading.Event()
    real = SessionStore.latest

    def gated(self: SessionStore):
        entered.set()
        assert release.wait(5.0), "the test never released the store"
        return real(self)

    monkeypatch.setattr(SessionStore, "latest", gated)
    return entered, release


async def test_ac8_both_commands_are_refused_while_busy_and_while_loading(
    make_app: AppFactory, save_session: SaveSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC8 (R9): during a turn and during a session load, /rename and /fork show the busy line and write nothing."""
    gate = Gate()
    original = save_session(chat("why is test_capture failing", "ok"))
    entered, release = _gate_latest(monkeypatch)
    app = make_app([[gate, *REPLY]], start=StartChoice("continue"))
    async with app.run_test() as pilot:
        await until(pilot, entered.is_set)
        await type_and_send(pilot, "/rename x")
        await pilot.pause()
        await type_and_send(pilot, "/fork")
        await pilot.pause()
        assert len([n for n in _notices(app) if "busy" in n and "a session is loading" in n]) == 2
        release.set()
        await settled(app)
        await type_and_send(pilot, "/rename")  # neither command took effect while loading
        await pilot.pause()
        assert _has(app, 'This session is titled "why is test_capture failing" (usage: /rename <new title>)')

        await type_and_send(pilot, "slow")
        await reached(gate)
        before = original.read_bytes()  # the turn's own message is saved by now; nothing more may be added
        await type_and_send(pilot, "/rename x")
        await pilot.pause()
        await type_and_send(pilot, "/fork")
        await pilot.pause()
        assert _has(app, "busy — press Esc to interrupt, then /rename")
        assert _has(app, "busy — press Esc to interrupt, then /fork")
        assert original.read_bytes() == before
        assert _sessions() == [original]

        gate.release.set()
        await settled(app)


async def test_ac10_both_commands_are_refused_in_shared_mode(serve) -> None:
    """AC10 (R11): in --shared, /rename and /fork show the not-available warning and change nothing."""
    from cli.tui.remote import RemotePort

    served = await serve([REPLY])
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with app.run_test() as pilot:
        port = app.port
        assert isinstance(port, RemotePort)
        await until(pilot, lambda: bool(port.session_id) and not port.switching)
        assert await port.list_sessions() == []

        await type_and_send(pilot, "/rename x")
        await pilot.pause()
        await type_and_send(pilot, "/fork")
        await pilot.pause()

        assert sum(NOT_SHARED in n for n in _notices(app)) >= 2
        assert await port.list_sessions() == []
        assert served.provider.requests == []


async def test_fork_copies_the_session_continues_in_the_copy_and_a_failed_copy_keeps_the_original(
    make_app: AppFactory, save_session: SaveSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a fork touches the original bytes or does not take the next message itself; a copy that cannot be
    # written leaves a stray session file or switches the app to a session that does not exist.
    original = save_session(chat("why is test_capture failing", "ok"))
    before = original.read_bytes()
    app = make_app([REPLY], start=StartChoice("continue"))
    async with app.run_test() as pilot:
        await settled(app)
        session_before = app.port.session_id

        with monkeypatch.context() as patch:
            patch.setattr(os, "link", lambda src, dst: (_ for _ in ()).throw(OSError(28, "No space left on device")))
            await type_and_send(pilot, "/fork")
            await settled(app)
        assert _has(app, "Could not fork the session:")
        assert _sessions() == [original] and original.read_bytes() == before
        assert app.port.session_id == session_before

        await type_and_send(pilot, "/fork")
        await settled(app)
        assert _has(app, "Forked ")
        files = _sessions()
        assert len(files) == 2 and original.read_bytes() == before
        fork = next(p for p in files if p != original)
        assert app.port.session_id != session_before

        await type_and_send(pilot, "next one")
        await settled(app)
        assert '"content":"next one"' in fork.read_text() and '"content":"next one"' not in original.read_text()
