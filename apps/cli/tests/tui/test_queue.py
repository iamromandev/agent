"""Message queueing in the app: messages sent during a turn wait and run as one turn, or come back to the box."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from core.engine.commands.loader import Command, Commands
from core.engine.provider.base import Done, ProviderError, TextDelta, ToolCall, ToolCallEvent
from core.host.session import SessionHost
from core.testing.fakes import FakeRunner, Gate
from src.tui.widgets.chat_input import ChatInput
from src.tui.widgets.queue_panel import QueuePanel
from src.tui.widgets.status import StatusBar
from src.tui.widgets.transcript import NoticeEntry, UserEntry

from tests.tui.conftest import AppFactory, reached, scripted, settled, type_and_send, until

REPLY = [TextDelta("ok"), Done(1, 1)]


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _box(app) -> str:
    return app.query_one(ChatInput).text


def _panel(app) -> QueuePanel:
    return app.query_one(QueuePanel)


def _users(app) -> list[str]:
    return [m.content for m in scripted(app).requests[-1][0] if m.role == "user"]


def _last_user(app) -> str:
    return _users(app)[-1]


def _commands(*commands: Command) -> Commands:
    return Commands({c.name: c for c in commands}, ())


REVIEW = Command("review", "Review: $ARGUMENTS", None, "global")


async def _hold(pilot, app, gate: Gate, first: str = "first") -> None:
    await type_and_send(pilot, first)
    await reached(gate)


async def test_the_panel_exists_and_is_hidden_at_start(make_app: AppFactory) -> None:
    app = make_app()
    async with app.run_test():
        assert not _panel(app).display and _panel(app).plain == ""






async def test_ac3_a_mention_in_the_queue_is_attached(make_app: AppFactory, tmp_path: Path) -> None:
    (tmp_path / "x.txt").write_text("file body\n")
    gate = Gate()
    app = make_app([[gate], REPLY])
    async with app.run_test() as pilot:
        await _hold(pilot, app, gate)
        await type_and_send(pilot, "see @x.txt ")
        await pilot.pause()
        gate.release.set()
        await until(pilot, lambda: len(scripted(app).requests) == 2 and not app.host.turn_active)

        last = _last_user(app)
        assert last.startswith("see @x.txt") and "file body" in last and '<attached path="' in last






async def test_ac6_a_mix_of_message_and_command_has_no_label(make_app: AppFactory) -> None:
    gate = Gate()
    app = make_app([[gate], REPLY], commands=_commands(REVIEW))
    async with app.run_test() as pilot:
        await _hold(pilot, app, gate)
        await type_and_send(pilot, "hi")
        await type_and_send(pilot, "/review x")
        gate.release.set()
        await settled(app)
        await pilot.pause()

        assert _last_user(app) == "hi\n\nReview: x"
        assert list(app.query(UserEntry))[-1].label in (None, "")






async def test_ac8_whitespace_is_not_queued(make_app: AppFactory) -> None:
    gate = Gate()
    app = make_app([[gate]])
    async with app.run_test() as pilot:
        await _hold(pilot, app, gate)
        await type_and_send(pilot, "   ")
        await pilot.pause()
        assert not app.host.queue and not _panel(app).display
        gate.release.set()
        await settled(app)




async def test_ac10_an_error_puts_the_queue_back(make_app: AppFactory) -> None:
    gate = Gate()
    app = make_app([[gate, ProviderError("boom")], REPLY])
    async with app.run_test() as pilot:
        await _hold(pilot, app, gate)
        await type_and_send(pilot, "a")
        gate.release.set()
        await settled(app)
        await pilot.pause()

        assert len(scripted(app).requests) == 1 and _box(app) == "a" and not _panel(app).display






async def test_ac13_something_queued_during_the_merged_turn_runs_after_it(make_app: AppFactory) -> None:
    first, second = Gate(), Gate()
    app = make_app([[first], [second], REPLY])
    async with app.run_test() as pilot:
        await _hold(pilot, app, first)
        await type_and_send(pilot, "a")
        first.release.set()
        await reached(second)
        await type_and_send(pilot, "b")
        await pilot.pause()
        assert _panel(app).plain == "b"
        second.release.set()
        await settled(app)
        await pilot.pause()

        assert len(scripted(app).requests) == 3 and _last_user(app) == "b"






async def test_ac16_quitting_with_a_queue_exits_cleanly(make_app: AppFactory) -> None:
    gate = Gate()
    app = make_app([[gate], REPLY])
    async with app.run_test() as pilot:
        await _hold(pilot, app, gate)
        await type_and_send(pilot, "a")
        await pilot.pause()
        app.exit()
    assert len(scripted(app).requests) == 1






class _SlowRunner(FakeRunner):
    """A hook runner that waits for `gate` before it answers."""

    def __init__(self, gate: asyncio.Event, answer: Callable[[str, dict[str, Any]], Any]) -> None:
        super().__init__(answer)
        self.gate = gate

    async def run(self, command: str, stdin: bytes, timeout: float, env_extra: Mapping[str, str], *, event: str = ""):
        await self.gate.wait()
        return await super().run(command, stdin, timeout, env_extra)




async def test_ac21_escape_after_done_while_init_checks_the_file_restores_the_queue(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    hold = asyncio.Event()

    async def slow_check(self) -> None:
        await hold.wait()

    monkeypatch.setattr(SessionHost, "_check_init", slow_check)
    prints = iter(range(100))
    monkeypatch.setattr("core.host.session.fingerprint", lambda _path: next(prints))  # AGENTS.md "changed": the check runs
    app = make_app([REPLY, REPLY])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/init")
        await until(pilot, lambda: app.host.job_status == "done")
        await type_and_send(pilot, "a")
        await pilot.pause()
        assert _panel(app).plain == "a"
        await pilot.press("escape")
        await settled(app)
        await pilot.pause()

        assert len(scripted(app).requests) == 1 and _box(app) == "a" and not _panel(app).display


async def _compact_with_failing_summary(pilot, app) -> Gate:
    for text in ("one", "two", "three"):
        await type_and_send(pilot, text)
        await settled(app)
    gate = Gate()
    scripted(app).script.insert(0, [gate, ToolCallEvent(ToolCall("x", "read", {})), Done(10, 0)])
    await type_and_send(pilot, "/compact")
    await reached(gate)
    return gate




@pytest.mark.parametrize("key", ["escape", "ctrl+c"])
async def test_interrupting_compact_puts_the_queue_back(make_app: AppFactory, key: str) -> None:
    app = make_app([REPLY, REPLY, REPLY, REPLY])
    async with app.run_test() as pilot:
        await _compact_with_failing_summary(pilot, app)
        before = len(scripted(app).requests)
        await type_and_send(pilot, "a")
        await pilot.pause()
        await pilot.press(key)
        await settled(app)
        await pilot.pause()

        assert len(scripted(app).requests) == before and _box(app) == "a" and not app.query_one(StatusBar).busy




