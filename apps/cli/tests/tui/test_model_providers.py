"""`/model` across providers: the picker lists provider models with their windows, a failing provider is a warning and
the rest still list, and picking one switches the run to it (AC7, AC8, R18)."""

from __future__ import annotations

from engine.testing.fakes import FakeCatalog
from sdk.models import ModelInfo
from textual.widgets import OptionList

from cli.tui.screens.models import ModelPicker
from cli.tui.widgets.status import StatusBar
from cli.tui.widgets.transcript import NoticeEntry
from tests.tui.conftest import AppFactory, type_and_send, until


class _Routed(FakeCatalog):
    """What `RoutedCatalog` offers the host: a `listing()` with failure lines, and names routed by prefix."""

    async def listing(self) -> tuple[list[ModelInfo], list[str]]:
        return await self.list(), ["down: could not list models (cannot reach down at http://127.0.0.1:1/v1)"]

    def scoped(self, name: str) -> FakeCatalog:
        return self


async def test_the_picker_lists_provider_models_and_warns_about_a_dead_provider(make_app: AppFactory) -> None:
    # Bug caught: one unreachable provider empties the picker (or is silent), or a provider row shows no window.
    catalog = _Routed(["fake", "ok/m1"], lengths={"fake": 8000, "ok/m1": 4096})
    app = make_app(catalog=catalog)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/model")
        await until(pilot, lambda: isinstance(app.screen, ModelPicker))
        picker = app.screen.query_one(OptionList)
        rows = [str(picker.get_option_at_index(i).prompt) for i in range(picker.option_count)]
        assert "ok/m1" in rows[1] and "ctx 4,096" in rows[1]
        await pilot.press("down", "enter")
        await until(pilot, lambda: app.query_one(StatusBar).model == "ok/m1")
        texts = [e.text for e in app.query(NoticeEntry)]
        assert any("down: could not list models" in n for n in texts), texts


async def test_a_length_the_listing_carries_is_used_without_asking_again(make_app: AppFactory) -> None:
    # Bug caught: the picker asks the catalog once per row even when the listing has the length (one `/models`
    # download per provider model), so rows show `ctx ?` and the switch warns about AGENT_NUM_CTX.
    catalog = _Routed([ModelInfo("fake"), ModelInfo("ok/m1", context_length=4096)], lengths={"fake": 8000})
    app = make_app(catalog=catalog)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/model")
        await until(pilot, lambda: isinstance(app.screen, ModelPicker))
        picker = app.screen.query_one(OptionList)
        assert "ctx 4,096" in str(picker.get_option_at_index(1).prompt)
        await pilot.press("down", "enter")
        await until(pilot, lambda: app.query_one(StatusBar).model == "ok/m1")
        assert app.query_one(StatusBar).window == 4096
        assert "ok/m1" not in catalog.length_calls
        assert not any("AGENT_NUM_CTX" in e.text for e in app.query(NoticeEntry))
