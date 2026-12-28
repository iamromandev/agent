"""The bare `/model` picker: rows, the switch, Esc, failures, and that the input stays usable while it loads."""

from __future__ import annotations

import pytest
from engine.testing.fakes import FakeCatalog
from sdk.models import ModelInfo
from textual.containers import Vertical
from textual.widgets import OptionList

from src.ui.screens.models import FilterInput, ModelPicker
from src.ui.widgets.status import StatusBar
from src.ui.widgets.transcript import NoticeEntry
from tests.ui.conftest import AppFactory, screen_text, type_and_send, until

GIB = 1024**3


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


async def _open(app, pilot, command: str = "/model") -> None:
    await type_and_send(pilot, command)
    await until(pilot, lambda: isinstance(app.screen, ModelPicker))


def _catalog(**kwargs) -> FakeCatalog:
    models = [ModelInfo("fake", 2 * GIB, "7.6B"), ModelInfo("other", None, None)]
    return FakeCatalog(models, lengths={"fake": 32768}, **kwargs)


async def test_escape_changes_nothing(make_app: AppFactory) -> None:
    app = make_app(catalog=_catalog())
    async with app.run_test() as pilot:
        await _open(app, pilot)
        await pilot.press("down")
        await pilot.press("escape")
        await pilot.pause()
        await until(pilot, lambda: not isinstance(app.screen, ModelPicker))
        assert app.query_one(StatusBar).model == "fake"
        assert not app.host.switching


async def test_a_second_bare_model_while_the_picker_is_open_is_refused(make_app: AppFactory) -> None:
    app = make_app(catalog=_catalog())
    async with app.run_test() as pilot:
        await _open(app, pilot)
        await app._command("/model")
        await pilot.pause(0.1)
        assert sum(isinstance(s, ModelPicker) for s in app.screen_stack) == 1
        assert any("already" in n for n in _notices(app))


async def test_typing_filters_the_list_and_the_arrows_and_enter_still_work(make_app: AppFactory) -> None:
    # Bug caught (R14, AC12): only the start of a name matches, or case counts; the arrows move the cursor in the box
    # instead of the list; Enter picks by the row's old number; at 80x24 the box pushes rows off the dialog.
    names = [f"vendor/model-{n}" for n in range(500)]
    names[100], names[300], names[400] = "a/Claude-Sonnet", "b/person-7b", "c/sonar"
    app = make_app(catalog=FakeCatalog(["fake", *names, ModelInfo("a/no-tools-sonnet", tools=False)]))
    async with app.run_test(size=(80, 24)) as pilot:
        await _open(app, pilot)
        rows = app.screen.query_one(OptionList)

        def shown() -> list[str]:
            return [str(rows.get_option_at_index(n).prompt).split()[0] for n in range(rows.option_count)]

        assert len(shown()) == 501 and app.screen.query_one(Vertical).content_region.contains_region(rows.region)
        await pilot.press("pagedown")
        assert (rows.highlighted or 0) > 1
        await pilot.press(*"SON")
        assert shown() == ["a/Claude-Sonnet", "b/person-7b", "c/sonar"] and rows.highlighted == 0
        await pilot.press(*"zz")
        assert shown() == [] and "no match" in screen_text(app)
        await pilot.press("enter", "backspace", "backspace")
        assert "no match" not in screen_text(app)
        await pilot.press("down", "down", "up", "enter")
        await until(pilot, lambda: app.query_one(StatusBar).model == "b/person-7b")
        await _open(app, pilot)
        box = app.screen.query_one(FilterInput)
        box.value = "sonar"
        await box.action_list("select")  # an Enter that overtakes the change event picks from what was typed
        await until(pilot, lambda: app.query_one(StatusBar).model == "c/sonar")
        await type_and_send(pilot, "/model a/no-tools-sonnet")  # not offered, but it can be named
        await until(pilot, lambda: app.query_one(StatusBar).model == "a/no-tools-sonnet")


@pytest.mark.parametrize(("size", "resized"), [((80, 24), (120, 40)), ((200, 60), (80, 24))])
async def test_a_long_list_leaves_no_empty_rows_in_the_dialog(make_app: AppFactory, size: tuple[int, int], resized: tuple[int, int]) -> None:
    # Bug caught: the dialog is sized for more rows than the list may show, so it ends in empty ones.
    app = make_app(catalog=FakeCatalog(["fake", *(f"vendor/model-{n}" for n in range(500))]))
    async with app.run_test(size=size) as pilot:
        await _open(app, pilot)
        box, rows = app.screen.query_one(Vertical), app.screen.query_one(OptionList)
        for now in (size, resized):
            await pilot.resize_terminal(*now)
            await until(pilot, lambda now=now: rows.region.height == now[1] * 60 // 100)
            await pilot.pause()
            assert box.content_region.bottom == rows.region.bottom
