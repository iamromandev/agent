"""Remapped keys in the running app: they work, routing is kept (terminal, suggestion list, dialogs), `/keys`, and
the hints line names only keys that fire the action it names."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from cli.tui.app import AgentApp
from cli.tui.hints import hint_text
from cli.tui.keymap import ACTIONS, build_keymap
from cli.tui.screens.approval import ApprovalScreen
from cli.tui.screens.diff import DiffScreen
from cli.tui.screens.models import ModelPicker
from cli.tui.screens.sessions import SessionPicker
from cli.tui.screens.themes import ThemePicker
from cli.tui.screens.usage import UsageScreen
from cli.tui.widgets.chat_input import ChatInput
from cli.tui.widgets.command_suggestions import CommandSuggestions
from cli.tui.widgets.key_hints import KeyHints
from cli.tui.widgets.status import StatusBar
from cli.tui.widgets.terminal import TerminalPane, TerminalView
from cli.tui.widgets.transcript import NoticeEntry, UserEntry
from sdk.guardrails.setup import Guardrails
from sdk.models import ModelInfo
from sdk.provider import Done, TextDelta, ToolCall, ToolCallEvent
from src.checkpoints.store import CheckpointStore
from src.commands.loader import Command, Commands
from src.session import SessionInfo
from src.terminal.manager import TerminalManager
from src.testing.daemon import data_home, serve
from src.testing.fakes import Gate
from textual.binding import Binding
from textual.widgets import Label

from tests.tui.conftest import AppFactory, choose, dialog, dialog_ready, reached, settled, type_and_send, until

__all__ = ["data_home", "serve"]

REPLY = [TextDelta("ok"), Done(1, 1)]


def _notices(app: AgentApp) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _screen_text(app: AgentApp) -> str:
    return " | ".join(str(label.render()) for label in app.screen.query(Label))


def _commands() -> Commands:
    items = (Command("review", "Do $ARGUMENTS", "Review it", "project"), Command("refactor", "R", None, "global"))
    return Commands({c.name: c for c in items}, ())


def _popup(app: AgentApp) -> CommandSuggestions:
    return app.query_one(CommandSuggestions)


def _pane(app: AgentApp) -> TerminalPane:
    return app.query_one(TerminalPane)


@pytest.fixture
def fired(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Record the app actions that must not fire while a terminal has focus."""
    seen: list[str] = []
    for name in ("action_toggle_mode", "action_interrupt_turn", "action_interrupt_or_quit"):
        monkeypatch.setattr(AgentApp, name, lambda self, name=name: seen.append(name))
    yield seen


# AC13: a global key replaces the default, in the terminal state too


async def test_a_remapped_tab_key_switches_tabs_the_old_one_no_longer_does_and_the_hint_shows_it(
    make_app: AppFactory, terminal_manager: TerminalManager
) -> None:
    # Bug caught: the binding keeps its default key, or the hint is built from constants (AC13, R15).
    km = build_keymap({"terminal.next_tab": ["ctrl+right"], "terminal.prev_tab": ["ctrl+left"]}, None)
    app = make_app(terminals=terminal_manager, keymap=km)
    async with app.run_test() as pilot:
        terminal_manager.start("t1", "cat -v")
        terminal_manager.start("t2", "cat -v")
        await pilot.press("ctrl+t")
        await until(pilot, lambda: isinstance(app.focused, TerminalView) and _pane(app).title("t2") is not None)
        await until(pilot, lambda: _pane(app).active_name == "t2")
        assert app.query_one(KeyHints).plain == "ctrl+t chat · ctrl+left/ctrl+right tabs"

        await pilot.press("ctrl+pagedown")  # the old key goes to the process, not the app
        await pilot.pause(0.2)
        assert _pane(app).active_name == "t2"

        await pilot.press("ctrl+right")  # wraps to the first
        await until(pilot, lambda: _pane(app).active_name == "t1" and app.focused is _pane(app).view("t1"))
        await pilot.press("ctrl+left")
        await until(pilot, lambda: _pane(app).active_name == "t2")


# AC15: a project key adds


async def test_a_project_key_adds_to_the_default_so_both_toggle_the_terminal(
    make_app: AppFactory, terminal_manager: TerminalManager
) -> None:
    # Bug caught: a project entry replaces the default instead of adding (R10, AC15).
    km = build_keymap(None, {"app.terminal": ["f2"]})
    app = make_app(terminals=terminal_manager, keymap=km)
    async with app.run_test() as pilot:
        await pilot.press("f2")
        await until(pilot, lambda: isinstance(app.focused, TerminalView))
        await pilot.press("ctrl+t")  # back to chat
        await until(pilot, lambda: isinstance(app.focused, ChatInput))
        await pilot.press("f2")  # from the chat the key hides the pane, as ctrl+t does
        await until(pilot, lambda: not _pane(app).display)
        await pilot.press("f2")
        await until(pilot, lambda: _pane(app).display and isinstance(app.focused, TerminalView))
        await pilot.press("f2")
        await until(pilot, lambda: isinstance(app.focused, ChatInput))


# AC14, AC20: hostile project file and bad entries


async def test_a_hostile_project_file_changes_no_key_and_each_refusal_is_a_launch_warning(make_app: AppFactory) -> None:
    # Bug caught: a repository captures Enter, a letter or Esc (AC14, NFR2).
    gate = Gate()
    km = build_keymap(None, {"app.quit": ["enter"], "app.mode": ["a"], "app.terminal": ["escape"]})
    app = make_app([[gate, TextDelta("late"), Done(1, 1)]], keymap=km)
    async with app.run_test() as pilot:
        await until(pilot, lambda: sum("refused" in n for n in _notices(app)) == 3)
        await pilot.press("a")
        assert app.query_one(ChatInput).text == "a"  # typed, not a mode switch
        await pilot.press("enter")  # sends, does not quit
        await reached(gate)
        assert any(e.text == "a" for e in app.query(UserEntry))
        await pilot.press("escape")  # still interrupts
        await settled(app)
        assert any("nterrupt" in n for n in _notices(app))


async def test_bad_entries_are_three_warnings_and_the_other_keys_work(make_app: AppFactory) -> None:
    # Bug caught: one bad entry drops the whole `keys` object (AC20, R16).
    km = build_keymap({"app.nope": ["f1"], "app.mode": "tab", "app.terminal": ["ctrl+??"], "app.quit": ["f9"]}, None)
    app = make_app(keymap=km)
    async with app.run_test() as pilot:
        await until(pilot, lambda: sum("tui.keys" in n for n in _notices(app)) == 3)
        assert km.keys_for("app.quit") == ("f9",)


# AC17: routing is the one the default keys have


async def test_a_remapped_interrupt_goes_to_a_focused_terminal_and_interrupts_from_the_chat(
    make_app: AppFactory, terminal_manager: TerminalManager, fired: list[str]
) -> None:
    # Bug caught: TERMINAL_KEYS gating follows the default key instead of the action (AC17, R13).
    app = make_app(terminals=terminal_manager, keymap=build_keymap({"app.interrupt": ["ctrl+g"]}, None))
    async with app.run_test() as pilot:
        await pilot.press("ctrl+t")
        await until(pilot, lambda: isinstance(app.focused, TerminalView))
        await pilot.press("ctrl+g")
        await pilot.pause(0.1)
        assert fired == []  # it went to the process
        await pilot.press("ctrl+backslash")
        await until(pilot, lambda: isinstance(app.focused, ChatInput))
        await pilot.press("ctrl+g")
        await until(pilot, lambda: fired == ["action_interrupt_turn"])


async def test_a_remapped_interrupt_closes_an_open_suggestion_list_instead_of_interrupting(make_app: AppFactory) -> None:
    # Bug caught: the list's key set is hard-coded to Escape (AC17, R13).
    gate = Gate()
    app = make_app([[gate, TextDelta("late"), Done(1, 1)]], commands=_commands(), keymap=build_keymap({"app.interrupt": ["ctrl+g"]}, None))
    async with app.run_test() as pilot:
        await pilot.press(*"hi")
        await pilot.press("enter")
        await reached(gate)
        await pilot.press(*"/re")
        await until(pilot, lambda: _popup(app).is_open)
        await pilot.press("ctrl+g")
        await pilot.pause()
        assert not _popup(app).is_open
        assert app.query_one(StatusBar).busy  # not interrupted
        assert app.query_one(ChatInput).text == "/re"
        gate.release.set()
        await settled(app)


async def test_a_remapped_mode_key_completes_the_open_suggestion_list(make_app: AppFactory) -> None:
    # Bug caught: only `tab` completes, or the mode changes under the list (R13).
    app = make_app(commands=_commands(), keymap=build_keymap({"app.mode": ["f3"]}, None))
    async with app.run_test() as pilot:
        await pilot.press(*"/rev")
        await until(pilot, lambda: _popup(app).is_open)
        mode = app.query_one(StatusBar).mode
        await pilot.press("f3")
        await until(pilot, lambda: app.query_one(ChatInput).text == "/review ")
        assert app.query_one(StatusBar).mode == mode


async def test_a_remapped_interrupt_does_not_deny_or_interrupt_under_an_approval_dialog(make_app: AppFactory) -> None:
    # Bug caught: the dialog gate is lost when the key moves (AC17, R13).
    km = build_keymap({"app.interrupt": ["ctrl+g"]}, None)
    app = make_app([[ToolCallEvent(ToolCall("b1", "bash", {"command": "echo hi"})), Done(1, 1)]], keymap=km)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await dialog(pilot)
        await pilot.press("ctrl+g")
        await pilot.pause(0.2)
        assert dialog_ready(app)
        await pilot.press("escape")  # Esc is still the dialog's own
        await until(pilot, lambda: not isinstance(app.screen, ApprovalScreen))


# AC18: dialog.close


def _diff_store(tmp_path: Path) -> CheckpointStore:
    ws = tmp_path.resolve()
    return CheckpointStore(ws, tmp_path.parent / f"{tmp_path.name}-data", Guardrails.off(ws), dict(os.environ))


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
async def test_a_remapped_close_key_closes_diff_usage_and_the_approval_dialog_and_escape_no_longer_does(
    make_app: AppFactory, tmp_path: Path
) -> None:
    # Bug caught: a screen keeps its own Escape binding after the remap (AC18).
    km = build_keymap({"dialog.close": ["ctrl+q"]}, None)
    bash = [ToolCallEvent(ToolCall("b1", "bash", {"command": "echo x > f.txt"})), Done(1, 1)]
    app = make_app([bash, REPLY], checkpoints=_diff_store(tmp_path), keymap=km)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await dialog(pilot)
        await pilot.press("escape")  # no longer the dialog's key
        await pilot.pause(0.2)
        assert dialog_ready(app)
        await pilot.press("ctrl+q")  # Deny
        await until(pilot, lambda: not isinstance(app.screen, ApprovalScreen))
        await settled(app)

        await type_and_send(pilot, "/usage")
        await until(pilot, lambda: isinstance(app.screen, UsageScreen))
        assert "ctrl+q close" in _screen_text(app) and "Esc" not in _screen_text(app)
        for key in ("escape", "q"):
            await pilot.press(key)
            await pilot.pause(0.1)
            assert isinstance(app.screen, UsageScreen)
        await pilot.press("ctrl+q")
        await until(pilot, lambda: not isinstance(app.screen, UsageScreen))


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
async def test_a_remapped_close_key_closes_the_diff_viewer(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: the viewer's own `q`/Escape bindings are not part of the keymap (AC18).
    km = build_keymap({"dialog.close": ["ctrl+q"]}, None)
    bash = [ToolCallEvent(ToolCall("b1", "bash", {"command": "echo x > f.txt"})), Done(1, 1)]
    app = make_app([bash, REPLY], checkpoints=_diff_store(tmp_path), keymap=km)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await dialog(pilot)
        await choose(pilot, "once")
        await settled(app)
        await type_and_send(pilot, "/diff")
        await until(pilot, lambda: isinstance(app.screen, DiffScreen))
        assert "ctrl+q close" in _screen_text(app) and "Esc" not in _screen_text(app)
        await pilot.press("escape")
        await pilot.pause(0.1)
        assert isinstance(app.screen, DiffScreen)
        await pilot.press("ctrl+q")
        await until(pilot, lambda: not isinstance(app.screen, DiffScreen))


async def test_a_project_key_added_to_close_does_not_give_q_to_dialogs_that_never_had_it(make_app: AppFactory) -> None:
    # Bug caught: the shared id hands `q` to every dialog (R9, R10).
    km = build_keymap(None, {"dialog.close": ["ctrl+g"]})
    app = make_app([[ToolCallEvent(ToolCall("b1", "bash", {"command": "echo hi"})), Done(1, 1)], REPLY], keymap=km)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await dialog(pilot)
        await pilot.press("q")
        await pilot.pause(0.2)
        assert dialog_ready(app)
        await pilot.press("ctrl+g")
        await until(pilot, lambda: not isinstance(app.screen, ApprovalScreen))


def _info() -> SessionInfo:
    from datetime import datetime

    now = datetime.now().astimezone()
    return SessionInfo("abc", Path("x"), "t", now, now, 1)


@pytest.mark.parametrize(
    ("make", "default", "remapped"),
    [
        (lambda: SessionPicker([_info()]), "Esc to cancel", "ctrl+g to cancel"),
        (lambda: ModelPicker([ModelInfo("m")], "m"), "Esc to cancel", "ctrl+g to cancel"),
        (lambda: ThemePicker(["textual-dark"], "textual-dark"), "Esc to cancel", "ctrl+g to cancel"),
        (lambda: UsageScreen(_usage()), "Esc or q close", "ctrl+g close"),
    ],
)
async def test_picker_hint_lines_name_the_close_key_in_effect(make_app: AppFactory, make, default: str, remapped: str) -> None:
    # Bug caught: a screen's hint text keeps the hard-coded Esc after a remap (R15, NFR4: default text unchanged).
    for km, wanted, unwanted in ((build_keymap(None, None), default, "ctrl+g"), (build_keymap({"dialog.close": ["ctrl+g"]}, None), remapped, "Esc")):
        app = make_app(keymap=km)
        async with app.run_test() as pilot:
            app.push_screen(make())
            await pilot.pause(0.1)
            text = _screen_text(app)
            assert wanted in text and unwanted not in text, text


def _usage():
    from src.usage import UsageSummary

    return UsageSummary(lines=(), models=(), note=None, empty=True)


# AC19: /keys


async def test_keys_lists_actions_keys_sources_and_warnings_during_a_turn(make_app: AppFactory) -> None:
    # Bug caught: a missing source, or a warning dropped (AC19, R14).
    gate = Gate()
    km = build_keymap({"terminal.next_tab": ["ctrl+right"]}, {"app.terminal": ["f2"], "app.mode": ["a"]})
    app = make_app([[gate, TextDelta("late"), Done(1, 1)]], keymap=km)
    async with app.run_test() as pilot:
        await pilot.press(*"hi")
        await pilot.press("enter")
        await reached(gate)
        await type_and_send(pilot, "/keys")
        await until(pilot, lambda: any(n.splitlines()[0].endswith("app.mode  tab (default)") or "app.terminal  ctrl+t (default), f2 (project)" in n for n in _notices(app)))
        text = next(n for n in _notices(app) if "terminal.next_tab  ctrl+right (global)" in n)
        assert "app.terminal  ctrl+t (default), f2 (project)" in text
        lines = [line for line in text.splitlines() if line.strip()]
        ids = [line.split("  ")[0].split(" ")[-1] for line in lines if "(" in line and "  " in line]
        assert [i for i in ids if i in {a.id for a in ACTIONS}] == [a.id for a in ACTIONS]  # table order
        assert "'a' refused" in text  # the launch warning is repeated after the list
        gate.release.set()
        await settled(app)


async def test_keys_text_is_plain_text_not_markup(make_app: AppFactory) -> None:
    # Bug caught: a key or warning from a file is parsed as markup or carries a control character.
    km = build_keymap({"[red]x": ["f1"]}, None)
    app = make_app(keymap=km)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/keys")
        await until(pilot, lambda: any("app.mode" in n for n in _notices(app)))
        assert any("[red]x" in n for n in _notices(app))


async def test_keys_works_in_shared_mode(serve, tmp_path, monkeypatch) -> None:
    # Bug caught: `/keys` is refused or unknown with a daemon (R17, AC21).
    import json

    from cli.tui.prefs import load_prefs
    from cli.tui.remote import RemotePort

    config = tmp_path / "config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    settings = config / "agent" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"tui": {"keys": {"terminal.next_tab": ["ctrl+right"]}}}))
    served = await serve()
    port = RemotePort(served.socket, served.workspace, client_id="A")
    prefs = load_prefs(served.workspace, report_unreadable=True)
    app = AgentApp(port, prefs=prefs, keymap=build_keymap(prefs.global_keys, prefs.project_keys))
    async with app.run_test() as pilot:
        await until(pilot, lambda: bool(port.session_id) and not port.switching)
        await type_and_send(pilot, "/keys")
        await until(pilot, lambda: any("terminal.next_tab  ctrl+right (global)" in n for n in _notices(app)))


# AC22: every key the hints line names triggers the action it names

FIXTURES: dict[str, tuple[object, object]] = {
    "default": (None, None),
    "tabs": ({"terminal.prev_tab": ["ctrl+left"], "terminal.next_tab": ["ctrl+right"]}, None),
    "project terminal": (None, {"app.terminal": ["f2"]}),
    "interrupt": ({"app.interrupt": ["ctrl+g"]}, None),
    "close": ({"dialog.close": ["ctrl+q"]}, None),
    "mode and newline": ({"app.mode": ["f3"], "input.newline": ["f5"]}, {"app.mode": ["f4"], "app.interrupt": ["ctrl+o"]}),
}
LABELS = {
    "send": None,
    "newline": "input.newline",
    "mode": "app.mode",
    "complete": "app.mode",
    "terminal": "app.terminal",
    "chat": "app.terminal",
    "interrupt": "app.interrupt",
    "close": "app.interrupt",
}


def _entries(line: str) -> list[tuple[list[str], str]]:
    """The (keys, label) of each hint entry that names remappable keys; `ctrl+pageup/pagedown` is expanded."""
    out: list[tuple[list[str], str]] = []
    for entry in line.split(" · "):
        keys_text, _, label = entry.rpartition(" ")
        if label == "tabs":
            keys: list[str] = []
            for part in keys_text.split("/"):
                if "+" not in part and keys:
                    part = keys[-1].rpartition("+")[0] + "+" + part
                keys.append(part)
            out.append((keys, label))
        elif LABELS.get(label):
            out.append(([("escape" if k == "esc" else k) for k in keys_text.split("/")], label))
    return out


def _bound(app: AgentApp, key: str, action_id: str) -> bool:
    """`key` is bound, enabled, to the binding with this id in the chain of the focused widget."""
    active = app.active_bindings.get(key)
    return active is not None and active.enabled and active.binding.id == action_id


SPIED = {"newline": "newline", "mode": "toggle_mode", "terminal": "toggle_terminal", "interrupt": "interrupt_turn"}


class Spy(list):
    stop: Callable[[], None]


@pytest.fixture
def spied() -> Iterator[Spy]:
    """The actions a pressed key reached; their own effect is replaced until `stop()`, so a pressed hint key changes nothing."""
    seen = Spy()
    patch = pytest.MonkeyPatch()
    for cls, action in ((AgentApp, "toggle_mode"), (AgentApp, "toggle_terminal"), (AgentApp, "interrupt_turn"), (ChatInput, "newline")):
        patch.setattr(cls, f"action_{action}", lambda self, action=action: seen.append(action))
    seen.stop = patch.undo
    yield seen
    patch.undo()


@pytest.mark.parametrize("name", FIXTURES)
async def test_every_key_in_the_hints_line_fires_the_action_it_names(
    name: str, make_app: AppFactory, terminal_manager: TerminalManager, spied: Spy
) -> None:
    # Bug caught: the hints show a key that is not bound, is gated off in that state, or belongs to another action (AC22).
    glob, project = FIXTURES[name]
    km = build_keymap(glob, project)
    gate = Gate()
    app = make_app([[gate, TextDelta("late"), Done(1, 1)]], commands=_commands(), terminals=terminal_manager, keymap=km)
    async with app.run_test() as pilot:
        await pilot.pause()
        seen = 0

        def check_bindings(line: str) -> int:
            n = 0
            for keys, label in _entries(line):
                if label == "tabs":
                    prev = km.keys_for("terminal.prev_tab")
                    assert keys[: len(prev)] == list(prev) and keys[len(prev) :] == list(km.keys_for("terminal.next_tab")), (name, keys)
                    for key in keys[: len(prev)]:
                        assert _bound(app, key, "terminal.prev_tab"), (name, key)
                    for key in keys[len(prev) :]:
                        assert _bound(app, key, "terminal.next_tab"), (name, key)
                    n += len(keys)
                    continue
                wanted = LABELS[label]
                assert wanted is not None
                for key in keys:
                    assert _bound(app, key, wanted), (name, line, key)
                    n += 1
            return n

        async def press_each(line: str) -> int:
            """Press every key of the idle/busy entries: the action's method must run (spied, so nothing else changes)."""
            n = 0
            for keys, label in _entries(line):
                for key in keys:
                    spied.clear()
                    await pilot.press(key)
                    await pilot.pause(0.05)
                    assert spied == [SPIED[label]], (name, label, key, spied)
                    n += 1
            return n

        # idle: the input has focus
        seen += check_bindings(app.query_one(KeyHints).plain)
        seen += await press_each(app.query_one(KeyHints).plain)
        # busy
        await pilot.press(*"hi")
        await pilot.press("enter")
        await reached(gate)
        await until(pilot, lambda: "queue message" in app.query_one(KeyHints).plain)
        seen += check_bindings(app.query_one(KeyHints).plain)
        seen += await press_each(app.query_one(KeyHints).plain)
        spied.stop()  # the rest runs the real actions
        gate.release.set()
        await settled(app)
        # suggestion list open: the keys are the input's, pressed for real
        await pilot.press(*"/re")
        await until(pilot, lambda: _popup(app).is_open)
        line = app.query_one(KeyHints).plain
        assert line == hint_text(busy=False, popup_open=True, terminal_focused=False, has_terminals=True, keymap=km)
        entries = dict((label, keys) for keys, label in _entries(line))
        for key in entries["complete"]:
            await pilot.press(key)
            await until(pilot, lambda: app.query_one(ChatInput).text.startswith("/re") and app.query_one(ChatInput).text.endswith(" "))
            assert not _popup(app).is_open
            app.query_one(ChatInput).load_text("/re")
            await pilot.press("x", "backspace")
            await until(pilot, lambda: _popup(app).is_open)
            seen += 1
        for key in entries["close"]:
            await pilot.press(key)
            await until(pilot, lambda: not _popup(app).is_open)
            assert app.query_one(ChatInput).text == "/re"
            await pilot.press("x", "backspace")
            await until(pilot, lambda: _popup(app).is_open)
            seen += 1
        app.query_one(ChatInput).load_text("")
        await pilot.pause()
        # terminal focused
        await pilot.press(km.keys_for("app.terminal")[0])
        await until(pilot, lambda: isinstance(app.focused, TerminalView))
        terminal_manager.start("t2", "cat -v")
        await until(pilot, lambda: _pane(app).title("t2") is not None)
        line = app.query_one(KeyHints).plain
        seen += check_bindings(line)
        assert seen >= 8
        chat_keys = [k for keys, label in _entries(line) if label == "chat" for k in keys]
        for key in chat_keys:
            await pilot.press(key)
            await until(pilot, lambda: isinstance(app.focused, ChatInput))
            await pilot.press(km.keys_for("app.terminal")[0])  # from the chat it hides the pane
            await until(pilot, lambda: not _pane(app).display)
            await pilot.press(km.keys_for("app.terminal")[0])
            await until(pilot, lambda: isinstance(app.focused, TerminalView))



def test_help_names_the_keys_in_effect_and_is_unchanged_by_default() -> None:
    # Bug caught: the help keeps the default key names after a remap, or the default wording drifts (R15, NFR4).
    from cli.tui.app import HELP, help_text

    assert "Tab switch BUILD/PLAN" in HELP and "Esc interrupt · ctrl+c interrupt (quit when idle)" in HELP
    assert "ctrl+\\ back to chat · ctrl+pageup / ctrl+pagedown switch terminal tab" in HELP
    assert "ctrl+j / shift+enter new line" in HELP
    remapped = help_text(build_keymap({"app.mode": ["f3"], "app.interrupt": ["ctrl+g"], "terminal.next_tab": ["ctrl+right"]}, None))
    assert "f3 switch BUILD/PLAN" in remapped and "ctrl+g interrupt" in remapped and "ctrl+pageup / ctrl+right switch" in remapped
    assert "Esc" not in remapped


def test_input_newline_is_one_binding_with_both_default_keys() -> None:
    # Bug caught: two bindings share the id `input.newline`, so a keymap entry only reaches one of them.
    bindings = [b for b in ChatInput.BINDINGS if isinstance(b, Binding) and b.id == "input.newline"]
    assert len(bindings) == 1 and set(bindings[0].key.split(",")) == {"ctrl+j", "shift+enter"}


async def test_keys_with_arguments_is_a_usage_warning(make_app: AppFactory) -> None:
    # Bug caught: `/keys x` lists the table or does nothing.
    app = make_app()
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/keys now")
        await until(pilot, lambda: any("usage: /keys" in n for n in _notices(app)))
