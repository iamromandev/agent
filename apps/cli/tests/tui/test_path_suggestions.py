"""`@path` completion in the app (AC7)."""

from __future__ import annotations

from pathlib import Path

import pytest
from core.engine.provider.base import Done, TextDelta
from src.tui.app import AgentApp
from src.tui.widgets.chat_input import ChatInput
from src.tui.widgets.path_suggestions import PathSuggestions
from textual.pilot import Pilot

from tests.tui.conftest import AppFactory, scripted, settled, until

REPLY = [TextDelta("ok"), Done(1, 1)]


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x")
    (tmp_path / "src" / "b.py").write_text("x")
    (tmp_path / "my dir").mkdir()
    (tmp_path / "my dir" / "n.txt").write_text("x")
    (tmp_path / "my file.txt").write_text("x")
    (tmp_path / ".env").write_text("SECRET=1")
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "x").write_text("x")
    return tmp_path


def popup(app: AgentApp) -> PathSuggestions:
    return app.query_one(PathSuggestions)


def chosen(app: AgentApp) -> str:
    choice = popup(app).chosen()
    assert choice is not None
    return choice.path


def at(app: AgentApp, index: int) -> str:
    choice = popup(app).at(index)
    assert choice is not None
    return choice.path


def box(app: AgentApp) -> ChatInput:
    return app.query_one(ChatInput)


async def indexed(app: AgentApp, pilot: Pilot) -> None:
    await until(pilot, lambda: app.file_index.ready)




async def test_enter_on_an_exactly_typed_file_sends(make_app: AppFactory, ws: Path) -> None:
    app = make_app([REPLY], workspace=ws)
    async with app.run_test() as pilot:
        await indexed(app, pilot)
        await pilot.press(*"@src/a.py")
        await until(pilot, lambda: popup(app).is_open)
        await pilot.press("enter")
        await settled(app)

        assert len(scripted(app).requests) == 1
        assert box(app).text == ""
        assert not popup(app).is_open






async def test_tab_with_the_list_open_does_not_toggle_the_mode(make_app: AppFactory, ws: Path) -> None:
    app = make_app(workspace=ws)
    async with app.run_test() as pilot:
        await indexed(app, pilot)
        before = app.agent.mode
        await pilot.press(*"@sr")
        await until(pilot, lambda: popup(app).is_open)
        await pilot.press("tab")
        assert app.agent.mode is before






async def test_the_post_build_update_after_the_app_is_gone_does_not_raise(make_app: AppFactory, ws: Path) -> None:
    app = make_app(workspace=ws)
    async with app.run_test() as pilot:
        await indexed(app, pilot)
    await app._build_index()
