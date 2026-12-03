from __future__ import annotations

from cli.tui.widgets.chat_input import ChatInput
from cli.tui.widgets.status import StatusBar
from cli.tui.widgets.transcript import NoticeEntry, UserEntry
from src.provider.base import Done, TextDelta
from src.testing.fakes import Gate

from tests.tui.conftest import AppFactory, reached, scripted, type_and_send, until


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


async def test_a_message_cancelled_during_the_recheck_stays_in_the_input(make_app: AppFactory) -> None:
    app = make_app([[TextDelta("hi"), Done(1, 1)]], check_result="Model fake is not pulled")
    async with app.run_test() as pilot:
        await until(pilot, lambda: bool(app.query_one(StatusBar).error))
        gate = Gate()
        scripted(app).check_gate = gate

        await type_and_send(pilot, "one")
        await reached(gate)
        await pilot.press("escape")
        await until(pilot, lambda: not app.query_one(StatusBar).busy)

        assert app.query_one(ChatInput).text == "one"
        assert list(app.query(UserEntry)) == []
