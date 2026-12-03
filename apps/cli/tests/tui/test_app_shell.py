from __future__ import annotations

from cli.tui.widgets.chat_input import ChatInput
from cli.tui.widgets.status import StatusBar
from src.mode import Mode
from src.provider.base import Done, TextDelta

from tests.tui.conftest import AppFactory, scripted, settled


async def test_tab_toggles_the_mode_without_moving_focus(make_app: AppFactory) -> None:
    app = make_app()
    async with app.run_test() as pilot:
        assert app.focused is app.query_one(ChatInput)
        for mode, word in ((Mode.EDITS, "EDITS"), (Mode.PLAN, "PLAN"), (Mode.BUILD, "BUILD")):
            await pilot.press("tab")
            assert app.agent.mode is mode
            assert app.query_one(StatusBar).line.startswith(word)
            assert app.focused is app.query_one(ChatInput)


async def test_enter_on_blank_input_submits_nothing(make_app: AppFactory) -> None:
    app = make_app([[TextDelta("ok"), Done(1, 1)]])
    async with app.run_test() as pilot:
        await pilot.press("space", "enter")
        await settled(app)

    assert scripted(app).requests == []
