"""Remapped keys in the running app: they work, routing is kept (terminal, suggestion list, dialogs), `/keys`, and
the hints line names only keys that fire the action it names."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
from engine.checkpoints.store import CheckpointStore
from engine.terminal.manager import TerminalManager
from engine.testing.daemon import data_home, serve
from engine.testing.fakes import Gate
from sdk.guardrails.setup import Guardrails
from sdk.provider import Done, TextDelta, ToolCall, ToolCallEvent
from textual.widgets import Label

from src.config.keymap import build_keymap
from src.ui.app import AgentApp
from src.ui.screens.approval import ApprovalScreen
from src.ui.screens.usage import UsageScreen
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.key_hints import KeyHints
from src.ui.widgets.transcript import NoticeEntry, UserEntry
from tests.ui.conftest import AppFactory, dialog, dialog_ready, reached, settled, type_and_send, until

__all__ = ["data_home", "serve"]

REPLY = [TextDelta("ok"), Done(1, 1)]


def _notices(app: AgentApp) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _screen_text(app: AgentApp) -> str:
    return " | ".join(str(label.render()) for label in app.screen.query(Label))


# AC15: a project key adds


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


# AC17: routing is the one the default keys have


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


async def test_a_remapped_source_key_switches_the_diff_viewer_and_keys_lists_it(make_app: AppFactory, repo: Path) -> None:
    # Bug caught: the viewer keeping its own `d`, or its action missing from the table `/keys` prints.
    (repo / "a.py").write_text("changed\n")
    app = make_app([], keymap=build_keymap({"viewer.source": ["f6"]}, None))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/keys")
        await until(pilot, lambda: any("viewer.source  f6 (global)" in n for n in _notices(app)))
        await type_and_send(pilot, "/diff")
        await until(pilot, lambda: "Uncommitted · 1 file" in _screen_text(app))
        assert "f6 source" in _screen_text(app)
        await pilot.press("d")
        await pilot.pause(0.1)
        assert "Uncommitted · 1 file" in _screen_text(app)
        await pilot.press("f6")
        await until(pilot, lambda: "Last turn · 0 files" in _screen_text(app))


# AC19: /keys


async def test_keys_works_in_shared_mode(serve, tmp_path, monkeypatch) -> None:
    # Bug caught: `/keys` is refused or unknown with a daemon (R17, AC21).
    import json

    from src.config.prefs import load_prefs
    from src.ui.remote import RemotePort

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


HINT_FIXTURES: dict[str, tuple[object, object]] = {
    "default": (None, None),
    "find and queue": ({"chat.find": ["f8"], "input.queue": ["f6"]}, None),
    "tabs": ({"terminal.prev_tab": ["ctrl+left"], "terminal.next_tab": ["ctrl+right"]}, None),
    "project terminal": (None, {"app.terminal": ["f2"]}),
    "interrupt": ({"app.interrupt": ["ctrl+g"]}, None),
    "mode and newline": ({"app.mode": ["f3"], "input.newline": ["f5"]}, {"app.mode": ["f4"], "app.interrupt": ["ctrl+o"]}),
}
HINT_LABELS = {"find": "chat.find", "queue": "input.queue", "newline": "input.newline", "mode": "app.mode", "terminal": "app.terminal", "interrupt": "app.interrupt"}


def _hint_keys(line: str) -> list[tuple[str, str]]:
    """The (key, action id) of every entry of a hints line that names remappable keys; `ctrl+pageup/pagedown` is expanded."""
    out: list[tuple[str, str]] = []
    for entry in line.split(" · "):
        keys_text, _, label = entry.rpartition(" ")
        if label == "tabs":
            keys: list[str] = []
            for part in keys_text.split("/"):
                if "+" not in part and keys:
                    part = keys[-1].rpartition("+")[0] + "+" + part
                keys.append(part)
            out += [(k, "terminal.prev_tab" if i == 0 else "terminal.next_tab") for i, k in enumerate(keys)]
        elif label in HINT_LABELS:
            out += [("escape" if k == "esc" else k, HINT_LABELS[label]) for k in keys_text.split("/")]
    return out


async def test_every_key_in_the_hints_line_fires_the_action_it_names(
    make_app: AppFactory, terminal_manager: TerminalManager
) -> None:
    # Bug caught: the hints show a key that is not bound, is gated off in that state, or belongs to another action.
    failures: list[object] = []
    named = 0
    for name, (glob, project) in HINT_FIXTURES.items():
        gate = Gate()
        app = make_app([[gate, TextDelta("late"), Done(1, 1)]], terminals=terminal_manager, keymap=build_keymap(glob, project))
        async with app.run_test() as pilot:
            await pilot.pause()

            def check(state: str, app: AgentApp = app, name: str = name) -> int:
                entries = _hint_keys(app.query_one(KeyHints).plain)
                for key, action_id in entries:
                    active = app.active_bindings.get(key)
                    if active is None or not active.enabled or active.binding.id != action_id:
                        failures.append((name, state, key, action_id))
                return len(entries)

            named += check("idle")
            await pilot.press(*"hi")
            await pilot.press("enter")
            await reached(gate)
            await until(pilot, lambda app=app: "add to turn" in app.query_one(KeyHints).plain)
            named += check("busy")
            gate.release.set()
            await settled(app)
    assert not failures, failures
    assert named >= 8
