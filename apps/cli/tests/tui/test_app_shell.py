from __future__ import annotations

from core.engine.mode import Mode
from core.engine.provider.base import Done, TextDelta
from src.tui.widgets.chat_input import ChatInput
from src.tui.widgets.status import StatusBar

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
