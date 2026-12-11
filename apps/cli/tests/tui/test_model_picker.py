"""The bare `/model` picker: rows, the switch, Esc, failures, and that the input stays usable while it loads."""

from __future__ import annotations

from engine.testing.fakes import FakeCatalog
from sdk.models import ModelInfo

from cli.tui.screens.models import ModelPicker
from cli.tui.widgets.status import StatusBar
from cli.tui.widgets.transcript import NoticeEntry
from tests.tui.conftest import AppFactory, type_and_send, until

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
