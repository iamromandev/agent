"""`/theme`: the picker with a live preview, `/theme <name>`, saving, and the launch theme from the settings."""

from __future__ import annotations

import pytest
from cli.tui import styles
from cli.tui.prefs import Prefs, load_prefs
from cli.tui.screens.themes import ThemePicker
from cli.tui.themes import CustomTheme
from cli.tui.widgets.transcript import NoticeEntry
from rich.style import Style
from src.testing.daemon import data_home, serve
from textual.app import App
from textual.color import Color as TextualColor
from textual.screen import ModalScreen
from textual.theme import BUILTIN_THEMES, Theme
from textual.widgets import OptionList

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


def _prefs(*, glob: str | None = None, project: str | None = None, warnings: tuple[str, ...] = ()) -> Prefs:
    return Prefs(glob, project, None, None, warnings)


async def _open(app, pilot) -> None:
    await type_and_send(pilot, "/theme")
    await until(pilot, lambda: isinstance(app.screen, ThemePicker))


async def test_with_no_preferences_the_theme_is_the_apps_default(make_app: AppFactory) -> None:
    # Bug caught: the app sets a theme of its own when the user chose none (AC1, NFR4).
    app = make_app()
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app.theme == DEFAULT


async def test_the_launch_theme_comes_from_the_preferences_and_a_bad_one_warns(make_app: AppFactory) -> None:
    # Bug caught: the settings theme is ignored, or an unknown name is silent (AC2, AC3).
    app = make_app(prefs=_prefs(glob="nord", project="nope"))
    async with app.run_test() as pilot:
        await until(pilot, lambda: any("unknown theme 'nope'" in n for n in _notices(app)))
        assert app.theme == "nord"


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


async def test_enter_applies_and_saves_the_theme(make_app: AppFactory) -> None:
    # Bug caught: Enter applies the theme but never saves it (AC5).
    saver = Saver()
    app = make_app(save_theme=saver)
    async with app.run_test() as pilot:
        await _open(app, pilot)
        await pilot.press("down", "enter")
        await until(pilot, lambda: bool(saver.saved))
        assert app.theme == saver.saved[0] != DEFAULT


async def test_theme_with_a_name_switches_saves_and_names_the_project_theme(make_app: AppFactory) -> None:
    # Bug caught: a project theme that wins at the next launch is not mentioned (AC7).
    saver = Saver()
    app = make_app(save_theme=saver, prefs=_prefs(project="dracula"))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/theme nord")
        await until(pilot, lambda: saver.saved == ["nord"])
        assert app.theme == "nord"
        await until(pilot, lambda: any("the project sets theme 'dracula'; it will win at the next launch" in n for n in _notices(app)))


async def test_an_unknown_name_lists_the_themes_and_changes_nothing(make_app: AppFactory) -> None:
    # Bug caught: a typo switches to nothing, or leaves no hint of the valid names (AC6).
    saver = Saver()
    app = make_app(save_theme=saver)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/theme bogus")
        await until(pilot, lambda: any("nord" in n and "bogus" in n for n in _notices(app)))
        assert app.theme == DEFAULT and saver.saved == []


async def test_a_save_failure_is_a_warning_and_the_theme_holds_for_the_run(make_app: AppFactory) -> None:
    # Bug caught: an unwritable settings file loses the switch or crashes the app (AC8, NFR3).
    app = make_app(save_theme=Saver(OSError("read-only file")))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/theme nord")
        await until(pilot, lambda: any("theme not saved: read-only file; it holds for this run" in n for n in _notices(app)))
        assert app.theme == "nord"


async def test_without_a_saver_the_theme_still_changes_with_a_warning(make_app: AppFactory) -> None:
    # Bug caught: a mode with no settings file raises instead of saying so.
    app = make_app()
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/theme nord")
        await until(pilot, lambda: any("theme not saved: no settings file in this mode" in n for n in _notices(app)))
        assert app.theme == "nord"


async def test_a_failing_apply_restores_the_previous_theme_with_one_warning(make_app: AppFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: a theme that raises while applying leaves the app half-themed (NFR3).
    app = make_app(save_theme=Saver())
    async with app.run_test() as pilot:
        real = app._set_theme

        def boom(name: str) -> None:
            if name == "nord":
                raise RuntimeError("bad theme")
            real(name)

        monkeypatch.setattr(app, "_set_theme", boom)
        await type_and_send(pilot, "/theme nord")
        await until(pilot, lambda: any("bad theme" in n for n in _notices(app)))
        assert app.theme == DEFAULT
        assert sum("bad theme" in n for n in _notices(app)) == 1


async def test_a_failing_preview_restores_the_previous_theme_with_one_warning(make_app: AppFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: a theme that raises while previewed leaves the app on a broken theme, closes silently, or saves.
    saver = Saver()
    app = make_app(save_theme=saver)
    async with app.run_test() as pilot:
        monkeypatch.setattr(app, "_theme_names", lambda: [DEFAULT, "ghost"])  # "ghost" is not a registered theme
        await _open(app, pilot)
        await pilot.press("down")
        await until(pilot, lambda: not isinstance(app.screen, ThemePicker))
        await until(pilot, lambda: any("theme not applied" in n for n in _notices(app)))
        assert app.theme == DEFAULT and saver.saved == []
        assert sum("theme not applied" in n for n in _notices(app)) == 1


async def test_a_launch_theme_that_cannot_be_applied_is_a_launch_warning(make_app: AppFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: an exception while applying the settings theme crashes the launch or is silent.
    app = make_app(prefs=_prefs(glob="nord"))

    def boom(name: str) -> None:
        raise RuntimeError("bad theme")

    monkeypatch.setattr(app, "_set_theme", boom)
    async with app.run_test() as pilot:
        await until(pilot, lambda: any("theme 'nord' not applied: bad theme" in n for n in _notices(app)))
        assert app.theme == DEFAULT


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


async def test_an_unknown_project_theme_is_not_announced(make_app: AppFactory) -> None:
    # Bug caught: a project theme that cannot be applied is said to "win at the next launch" (it will not).
    saver = Saver()
    app = make_app(save_theme=saver, prefs=_prefs(project="nope"))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/theme nord")
        await until(pilot, lambda: saver.saved == ["nord"])
        await pilot.pause(0.1)
        assert not any("the project sets theme" in n for n in _notices(app))


async def test_theme_is_refused_while_the_model_list_loads(make_app: AppFactory) -> None:
    # Bug caught: the theme picker opens while /model is loading, and the model picker then stacks on it.
    from src.testing.fakes import FakeCatalog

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


async def test_a_picker_is_not_opened_over_another_dialog(make_app: AppFactory) -> None:
    # Bug caught: /theme stacks a picker on an open dialog.
    app = make_app()
    async with app.run_test() as pilot:
        app.push_screen(ModalScreen())
        await pilot.pause()
        await app._command("/theme")
        await pilot.pause(0.1)
        assert not any(isinstance(s, ThemePicker) for s in app.screen_stack)


async def test_in_shared_mode_the_theme_is_saved_by_the_daemon(serve, tmp_path, monkeypatch) -> None:
    # Bug caught: the --shared client writes the global file itself (the daemon's watch would revoke its rules) or
    # the prefs are not read there (AC21, R17, R18).
    import json

    from cli.tui.app import AgentApp
    from cli.tui.remote import RemotePort

    config = tmp_path / "config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    settings = config / "agent" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"tui": {"theme": "nord"}}))
    served = await serve()
    port = RemotePort(served.socket, served.workspace, client_id="A")
    app = AgentApp(port, prefs=load_prefs(served.workspace, report_unreadable=True), save_theme=port.save_theme)
    async with app.run_test() as pilot:
        await until(pilot, lambda: bool(port.session_id) and not port.switching)
        assert app.theme == "nord"
        await type_and_send(pilot, "/theme dracula")
        await until(pilot, lambda: json.loads(settings.read_text()).get("tui") == {"theme": "dracula"})
        assert app.theme == "dracula"
        assert served.daemon.rt.config_guard.changes == []


def _custom(name: str = "acme", source="project") -> CustomTheme:
    return CustomTheme(Theme(name=name, primary="#112233", warning="#abcdef", error="#fedcba"), source)


async def test_a_custom_theme_is_selectable_by_command_and_by_settings(make_app: AppFactory) -> None:
    # Bug caught: custom themes are not registered before the launch theme is picked (R6, AC9).
    app = make_app(themes=[_custom()], prefs=_prefs(glob="acme"), save_theme=Saver())
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app.theme == "acme"
    saver = Saver()
    app = make_app(themes=[_custom()], save_theme=saver)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/theme acme")
        await until(pilot, lambda: saver.saved == ["acme"])
        assert app.theme == "acme"


async def test_the_picker_marks_custom_themes_with_their_source_as_plain_text(make_app: AppFactory) -> None:
    # Bug caught: the source label is missing, or a theme name is parsed as markup.
    app = make_app(themes=[_custom("acme", "global"), _custom("proj", "project")])
    async with app.run_test() as pilot:
        await _open(app, pilot)
        rows = [str(o.prompt) for o in app.screen.query_one(OptionList).options]
        assert any(r.strip().startswith("acme") and r.endswith("(global)") for r in rows)
        assert any(r.strip().startswith("proj") and r.endswith("(project)") for r in rows)
        assert not any(r.endswith(")") for r in rows if "nord" in r)


async def test_notices_follow_the_chosen_theme_and_stay_ansi_otherwise(make_app: AppFactory) -> None:
    # Bug caught: the palette changes without a chosen theme (NFR4), or does not follow /theme (AC12).
    app = make_app(save_theme=Saver())
    async with app.run_test() as pilot:
        await pilot.pause()
        assert styles.palette() is styles.ANSI
        await type_and_send(pilot, "/theme dracula")
        await until(pilot, lambda: styles.palette() is not styles.ANSI)
        await type_and_send(pilot, "/theme bogus")
        await until(pilot, lambda: any("bogus" in n for n in _notices(app)))
        last = list(app.query(NoticeEntry))[-1]
        mark = last.gutter_mark
        assert mark is not None and isinstance(mark.style, Style) and mark.style.color is not None
        assert mark.style.color.name == TextualColor.parse(BUILTIN_THEMES["dracula"].error).hex6.lower()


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


async def test_mounting_without_a_chosen_theme_resets_a_stale_palette_to_ansi(make_app: AppFactory) -> None:
    # Bug caught: a palette left by an earlier app in the process colours a new app that chose no theme (NFR4).
    styles.set_palette(styles.palette_of(BUILTIN_THEMES["dracula"]))
    assert styles.palette() is not styles.ANSI
    app = make_app()
    async with app.run_test() as pilot:
        await pilot.pause()
        assert styles.palette() is styles.ANSI
