from __future__ import annotations

import os

import pytest
from core.engine.provider.base import Done, TextDelta
from core.testing.fakes import Gate
from src.tui.widgets.status import StatusBar
from src.tui.widgets.transcript import AssistantEntry, NoticeEntry, Transcript, UserEntry
from textual.pilot import Pilot

from tests.tui.conftest import AppFactory, reached, settled, type_and_send, until


async def test_a_second_escape_while_the_queue_drains_loses_no_events(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider_gate, write_gate = Gate(), Gate()
    app = make_app(
        [
            [TextDelta("a"), TextDelta("b"), TextDelta("c"), provider_gate, Done(1, 1)],
            [TextDelta("next"), Done(1, 1)],
        ],
        context_window=2000,  # the prompt and tool specs alone are about 1,150 tokens
    )
    original = Transcript.write_assistant
    first = True

    async def slow_write(self: Transcript, delta: str) -> None:
        nonlocal first
        if first:  # the consumer stops here while the rest of the reply waits in the queue
            first = False
            write_gate.reached.set()
            await write_gate.release.wait()
        await original(self, delta)

    monkeypatch.setattr(Transcript, "write_assistant", slow_write)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await reached(write_gate)
        await reached(provider_gate)
        await pilot.press("escape")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        write_gate.release.set()
        await until(pilot, lambda: not app.query_one(StatusBar).busy)

        assert "".join(e.text for e in app.query(AssistantEntry)) == "abc"
        assert any("interrupted" in e.text for e in app.query(NoticeEntry))
        assert not app.query_one(StatusBar).busy

        await type_and_send(pilot, "again")
        await settled(app)
        await pilot.pause()

        kinds = [type(e).__name__ for e in app.query("#transcript > *")]
        assert kinds == ["UserEntry", "AssistantEntry", "NoticeEntry", "UserEntry", "AssistantEntry"]
        assert [e.text for e in app.query(AssistantEntry)] == ["abc", "next"]
        assert [e.text for e in app.query(UserEntry)] == ["go", "again"]




def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


async def _quit_with(pilot: Pilot, how: str) -> None:
    if how == "/quit":
        await type_and_send(pilot, "/quit")
    else:
        await pilot.press(how)


