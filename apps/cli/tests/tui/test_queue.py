"""Message queueing in the app: messages sent during a turn wait and run as one turn, or come back to the box."""

from __future__ import annotations

import asyncio

import pytest
from engine.host.session import SessionHost
from sdk.provider import Done, TextDelta

from cli.tui.widgets.chat_input import ChatInput
from cli.tui.widgets.queue_panel import QueuePanel
from tests.tui.conftest import AppFactory, scripted, settled, type_and_send, until

REPLY = [TextDelta("ok"), Done(1, 1)]


def _box(app) -> str:
    return app.query_one(ChatInput).text


def _panel(app) -> QueuePanel:
    return app.query_one(QueuePanel)


async def test_the_panel_exists_and_is_hidden_at_start(make_app: AppFactory) -> None:
    app = make_app()
    async with app.run_test():
        assert not _panel(app).display and _panel(app).plain == ""


async def test_ac21_escape_after_done_while_init_checks_the_file_restores_the_queue(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    hold = asyncio.Event()

    async def slow_check(self) -> None:
        await hold.wait()

    monkeypatch.setattr(SessionHost, "_check_init", slow_check)
    prints = iter(range(100))
    monkeypatch.setattr("engine.host.session.fingerprint", lambda _path: next(prints))  # AGENTS.md "changed": the check runs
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
