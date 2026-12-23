"""Messages sent during a turn: they wait in the panel, then join the turn, start the next one or come back to the box."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from engine.commands.loader import Command, Commands
from engine.hooks.config import HookEntry
from engine.hooks.runner import HookRun
from engine.hooks.setup import HookDecision, Hooks
from engine.host.session import SessionHost
from engine.testing.fakes import Gate, exit_run, ok_run
from sdk.provider import Done, TextDelta, ToolCall, ToolCallEvent

from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.queue_panel import QueuePanel
from src.ui.widgets.status import StatusBar
from src.ui.widgets.transcript import NoticeEntry, UserEntry
from tests.ui.conftest import AppFactory, reached, scripted, settled, type_and_send, until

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


READ = ToolCallEvent(ToolCall("c1", "read", {"path": "a.txt"}))


async def test_a_command_sent_mid_turn_waits_in_the_panel_then_stands_after_the_call_it_followed(
    make_app: AppFactory,
) -> None:
    # Bug caught: the panel keeps a message that was delivered, its entry is drawn above the running call or without
    # the command's label, or the reply after it goes on in an entry above it.
    gate = Gate()
    fix = Command("fix", "Fix this: $ARGUMENTS", None, "global")
    app = make_app(
        [[TextDelta("reading"), READ, gate, Done(1, 1)], REPLY],
        context_window=20_000,
        commands=Commands({"fix": fix}, ()),
    )
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await reached(gate)
        await type_and_send(pilot, "/fix it")
        await pilot.pause()
        assert _panel(app).plain == "/fix it" and len(app.query(UserEntry)) == 1
        gate.release.set()
        await settled(app)

        assert not _panel(app).display and _box(app) == ""
        kinds = [type(e).__name__ for e in app.query("#transcript > *")]
        assert kinds == ["UserEntry", "AssistantEntry", "ToolEntry", "UserEntry", "AssistantEntry"]
        assert [(e.text, e.label) for e in app.query(UserEntry)] == [("go", None), ("Fix this: it", "/fix (global)")]
        assert [m.content for m in scripted(app).requests[1][0] if m.role == "user"] == ["go", "Fix this: it"]


async def test_a_blocked_message_comes_back_when_the_turn_goes_on_with_another_one(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: the box gets nothing back because the end of the turn already started the next one.
    first, second, third = Gate(), Gate(), Gate()
    app = make_app([[READ, first, Done(1, 1)], [second, *REPLY], [third, *REPLY]], context_window=20_000)

    async def block_bad(text: str, emit) -> HookDecision:
        return HookDecision(text == "bad", "no", [], [])

    async with app.run_test() as pilot:
        monkeypatch.setattr(app.agent, "prompt_hooks", block_bad)
        await type_and_send(pilot, "go")
        await reached(first)
        await type_and_send(pilot, "bad")
        first.release.set()
        await reached(second)
        await type_and_send(pilot, "next")
        second.release.set()
        await reached(third)
        await until(pilot, lambda: _box(app) == "bad")

        assert app.query_one(StatusBar).busy and app.host.turn_active  # the next turn runs
        third.release.set()
        await settled(app)
        assert [e.text for e in app.query(UserEntry)] == ["go", "next"] and _box(app) == "bad"


async def test_a_message_sent_during_a_stop_hook_stands_between_the_two_replies(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Bug caught: the reply after the hook goes on in the entry above the message it answers.
    gate = Gate()

    class StopOnce:
        async def run(self, *args: object, **kwargs: object) -> HookRun:
            if gate.release.is_set():
                return ok_run()
            gate.reached.set()
            await gate.release.wait()
            return exit_run(2, "not yet")

    hooks = Hooks([HookEntry("Stop", "x", None, 5.0, "global")], [], StopOnce(), lambda: True, tmp_path)
    # The hook's notice would close the reply by itself: without it, only the message does.
    monkeypatch.setattr(hooks, "notices", lambda *args: [])
    app = make_app([REPLY, REPLY], context_window=20_000, hooks=hooks)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await reached(gate)
        await type_and_send(pilot, "more")
        gate.release.set()
        await settled(app)

        kinds = [type(e).__name__ for e in app.query("#transcript > *") if not isinstance(e, NoticeEntry)]
        assert kinds == ["UserEntry", "AssistantEntry", "UserEntry", "AssistantEntry"]
