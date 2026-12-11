"""`/theme`: the picker with a live preview, `/theme <name>`, saving, and the launch theme from the settings."""

from __future__ import annotations

from engine.testing.daemon import data_home, serve
from textual.app import App

from cli.tui import styles
from cli.tui.screens.themes import ThemePicker
from cli.tui.widgets.transcript import NoticeEntry
from tests.tui.conftest import AppFactory, type_and_send, until

__all__ = ["data_home", "serve"]

DEFAULT = App().theme


class Saver:
    def __init__(self, error: Exception | None = None) -> None:
        self.saved: list[str] = []
        self.error = error

    async def __call__(self, name: str) -> None:
        if self.error is not None:
            raise self.error
        self.saved.append(name)


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


async def _open(app, pilot) -> None:
    await type_and_send(pilot, "/theme")
    await until(pilot, lambda: isinstance(app.screen, ThemePicker))


async def test_moving_the_highlight_previews_and_escape_restores_without_saving(make_app: AppFactory) -> None:
    # Bug caught: the preview sticks after Esc, or Esc saves (AC4).
    saver = Saver()
    app = make_app(save_theme=saver)
    async with app.run_test() as pilot:
        await _open(app, pilot)
        await pilot.press("down")
        await until(pilot, lambda: app.theme != DEFAULT)
        await pilot.press("escape")
        await until(pilot, lambda: not isinstance(app.screen, ThemePicker))
        assert app.theme == DEFAULT
        assert saver.saved == []


async def test_a_hostile_name_is_shown_as_plain_escaped_text(make_app: AppFactory) -> None:
    # Bug caught: a typed name reaches the transcript as markup or with a raw escape sequence.
    app = make_app()
    async with app.run_test() as pilot:
        await app._command("/theme [red]x\x1b[31m")
        await until(pilot, lambda: any("unknown theme" in n for n in _notices(app)))
        shown = next(n for n in _notices(app) if "unknown theme" in n)
        assert "'[red]x\\x1b[31m'" in shown and "\x1b" not in shown


async def test_an_error_is_cut_before_it_is_escaped(make_app: AppFactory) -> None:
    # Bug caught: the reason is escaped and then cut, so an escape at the end is split ("x…x\" instead of "\x1b").
    app = make_app(save_theme=Saver(OSError("x" * 199 + "\x1b")))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/theme nord")
        await until(pilot, lambda: any("theme not saved" in n for n in _notices(app)))
        assert any("x\\x1b; it holds for this run" in n for n in _notices(app))


async def test_theme_is_refused_while_the_model_list_loads(make_app: AppFactory) -> None:
    # Bug caught: the theme picker opens while /model is loading, and the model picker then stacks on it.
    from engine.testing.fakes import FakeCatalog

    app = make_app(catalog=FakeCatalog(["m"], delay=2.0))
    async with app.run_test() as pilot:
        await until(pilot, lambda: app.port.refusal("/model") is None)  # the launch's session start is over
        await app._command("/model")
        await app._command("/theme")
        await pilot.pause(0.1)
        assert any("run /theme again" in n for n in _notices(app))
        assert not any(isinstance(s, ThemePicker) for s in app.screen_stack)


async def test_model_is_refused_while_the_theme_picker_is_pending(make_app: AppFactory) -> None:
    # Bug caught: /model starts listing while the theme picker is about to open, and its picker stacks on it.
    app = make_app()
    async with app.run_test() as pilot:
        await until(pilot, lambda: app.port.refusal("/model") is None)  # the launch's session start is over
        await app._command("/theme")
        await app._command("/model")
        assert any("run /model again" in n for n in _notices(app))
        assert not any(w.group == "model-pick" for w in app.workers)
        await until(pilot, lambda: isinstance(app.screen, ThemePicker))


async def test_escape_in_the_picker_returns_the_palette_to_ansi_when_no_theme_was_chosen(make_app: AppFactory) -> None:
    # Bug caught: a previewed palette sticks after Esc (NFR4).
    app = make_app()
    async with app.run_test() as pilot:
        await _open(app, pilot)
        await pilot.press("down")
        await until(pilot, lambda: styles.palette() is not styles.ANSI)
        await pilot.press("escape")
        await until(pilot, lambda: not isinstance(app.screen, ThemePicker))
        await until(pilot, lambda: styles.palette() is styles.ANSI)
