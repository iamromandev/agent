"""`$VISUAL`/`$EDITOR` on the prompt: the command, the round trip, every failure, and the app around it. No real editor
runs: `run` is a fake, or a small Python child."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shlex
import signal
import stat
import sys
import tempfile
from collections.abc import Callable, Generator
from pathlib import Path

import pytest
from engine.testing.fakes import Gate
from sdk.provider import Done, TextDelta
from textual.screen import ModalScreen

from src.config.keymap import build_keymap
from src.ui import editor
from src.ui.app import AgentApp
from src.ui.editor import EditorError, command, edit
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.transcript import NoticeEntry
from tests.ui.conftest import AppFactory, reached, scripted, settled, type_and_send, until


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The system temp folder of this test: nothing may be left in it."""
    folder = tmp_path / "scratch"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


def _writes(content: bytes, code: int = 0) -> Callable[[list[str]], int]:
    def run(argv: list[str]) -> int:
        Path(argv[-1]).write_bytes(content)
        return code

    return run


def test_visual_wins_over_editor_and_arguments_are_split() -> None:
    # Bug caught: `code --wait` is run as one program name, or EDITOR beats VISUAL (R9).
    assert command({"VISUAL": "code --wait", "EDITOR": "vi"}) == ["code", "--wait"]
    assert command({"VISUAL": "  ", "EDITOR": "'/a b/vi' -f"}) == ["/a b/vi", "-f"]
    assert command({"EDITOR": ""}) is None
    with pytest.raises(EditorError):
        command({"EDITOR": "vi 'x"})


def test_the_editor_gets_a_private_file_and_its_text_comes_back(scratch: Path) -> None:
    # Bug caught: a readable or left-over temp file, a lost or doubled final newline (R10, NFR2).
    seen: list[tuple[int, int, str, list[str]]] = []

    def run(argv: list[str]) -> int:
        file = Path(argv[-1])
        seen.append((stat.S_IMODE(file.stat().st_mode), stat.S_IMODE(file.parent.stat().st_mode), file.read_text(), argv[:-1]))
        (file.parent / ".prompt.md.swp").write_text("swap")
        file.write_bytes(file.read_bytes() + b"more\r\n\r\n")
        return 0

    assert edit("first\n", ["ed", "-x"], run) == "first\n\nmore\n"
    assert seen == [(0o600, 0o700, "first\n\n", ["ed", "-x"])]
    assert edit("", ["ed"], _writes(b"")) == ""
    assert list(scratch.iterdir()) == []


def test_every_failure_says_why_and_leaves_no_file(scratch: Path) -> None:
    # Bug caught: a failure replaces the box with garbage or leaves the prompt in /tmp (R11, NFR2).
    cases: tuple[tuple[Callable[[list[str]], int], str], ...] = (
        (_writes(b"x", 3), "status 3"),
        (_writes(b"x", -9), "signal 9"),
        (_writes(b"\xff\xfe"), "UTF-8"),
        (_writes(b"x" * (editor.MAX_BYTES + 1)), "1 MB"),
        (lambda argv: os.unlink(argv[-1]) or 0, "could not read"),
    )
    for run, reason in cases:
        with pytest.raises(EditorError, match=reason):
            edit("text", ["ed"], run)
    with pytest.raises(EditorError, match="could not start"):
        edit("text", ["no-such-editor-anywhere"])
    assert list(scratch.iterdir()) == []


def test_interrupts_are_ignored_here_but_not_in_the_child_and_restored(scratch: Path) -> None:
    # Bug caught: ctrl+c in the editor kills the app, the child inherits SIG_IGN, or the handlers stay replaced (R13).
    heard: list[int] = []
    before = {s: signal.signal(s, lambda n, _: heard.append(n)) for s in (signal.SIGINT, signal.SIGQUIT)}
    try:
        mine = {s: signal.getsignal(s) for s in before}
        child = (
            "import os, signal, sys\n"
            "if signal.SIG_IGN in (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGQUIT)): sys.exit(9)\n"
            "os.kill(os.getppid(), signal.SIGINT); os.kill(os.getppid(), signal.SIGQUIT)\n"
            "open(sys.argv[2], 'w').write(sys.argv[1])\n"
        )
        assert edit("text", [sys.executable, "-c", child, "an argument"]) == "an argument"
        assert heard == [] and {s: signal.getsignal(s) for s in before} == mine

        with pytest.raises(EditorError):
            edit("text", ["no-such-editor-anywhere"])
        assert {s: signal.getsignal(s) for s in before} == mine
    finally:
        for sig, previous in before.items():
            signal.signal(sig, previous)


def _editor(script: str) -> str:
    return shlex.join([sys.executable, "-c", script])


APPEND = _editor("import sys; open(sys.argv[1], 'a').write('added\\n')")


def _suspendable(app: AgentApp) -> list[str]:
    """A headless app cannot suspend: stand in for it, recording that the app took the terminal back. As Textual's
    own `suspend`, it does not come back when an exception passes through it."""
    log: list[str] = []

    @contextlib.contextmanager
    def suspend() -> Generator[None]:
        log.append("suspended")
        yield
        log.append("resumed")

    app.suspend = suspend  # ty: ignore[invalid-assignment]
    return log


def _notes(app: AgentApp) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


async def test_the_key_and_the_command_edit_the_box_and_send_nothing(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: the text is sent, appended to the old one, or the editor gets the wrong text (AC8, AC11).
    monkeypatch.setenv("VISUAL", APPEND)
    monkeypatch.setenv("EDITOR", "false")
    app = make_app(keymap=build_keymap({"input.editor": ["f6"]}, None))
    log = _suspendable(app)
    async with app.run_test() as pilot:
        box = app.query_one(ChatInput)
        await pilot.press(*"typed", "f6")
        await pilot.pause()
        assert box.text == "typed\nadded" and box.cursor_location == (1, 5) and box.has_focus

        box.clear()
        await type_and_send(pilot, "/editor hello")
        await pilot.pause()
        assert box.text == "hello\nadded"

        monkeypatch.setenv("VISUAL", _editor("import sys; open(sys.argv[1], 'w').close()"))
        await pilot.press("f6")
        await pilot.pause()
        assert box.text == ""
        assert scripted(app).requests == [] and log == ["suspended", "resumed"] * 3

        await type_and_send(pilot, "/help")
        await type_and_send(pilot, "/keys")
        await until(pilot, lambda: any("input.editor  f6 (global)" in n for n in _notes(app)))
        (shown,) = [n for n in _notes(app) if "Enter send" in n]
        assert "f6 or /editor [text] edit the prompt in $EDITOR" in shown
        assert "Up / Down recall earlier prompts" in shown


async def test_a_failed_edit_keeps_the_text_and_says_why_once(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: the box is emptied, the terminal is not taken back, or `SuspendNotSupported` takes the app down (AC9).
    monkeypatch.delenv("EDITOR", raising=False)
    for value, reason, can_suspend in (
        ("", "set $VISUAL or $EDITOR", True),
        (_editor("raise SystemExit(2)"), "status 2", True),
        (APPEND, "cannot suspend", False),  # a headless app as it is
    ):
        monkeypatch.setenv("VISUAL", value)
        app = make_app()
        log = _suspendable(app) if can_suspend else []
        async with app.run_test() as pilot:
            box = app.query_one(ChatInput)
            await pilot.press(*"typed", "ctrl+g")
            await pilot.pause()
            assert box.text == "typed" and len([n for n in _notes(app) if reason in n]) == 1, reason

            box.clear()
            await type_and_send(pilot, "/editor hello")
            await pilot.pause()
            assert box.text == "/editor hello"
            assert log.count("suspended") == log.count("resumed")


async def test_no_editor_starts_during_a_turn_or_over_a_dialog(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: suspending freezes a running turn or an open dialog (AC10, R12).
    started: list[str] = []
    monkeypatch.setattr(editor, "edit", lambda text, argv: started.append(text) or text)
    monkeypatch.setenv("VISUAL", "ed")
    gate = Gate()
    app = make_app([[gate, TextDelta("ok"), Done(1, 1)]])
    _suspendable(app)
    async with app.run_test() as pilot:
        box = app.query_one(ChatInput)
        await type_and_send(pilot, "go")
        await reached(gate)
        await pilot.press(*"mid", "ctrl+g")
        await pilot.pause()
        assert box.text == "mid"
        box.clear()
        await type_and_send(pilot, "/editor x")
        await pilot.pause()
        assert box.text == "/editor x" and len([n for n in _notes(app) if "busy" in n]) == 2
        gate.release.set()
        await settled(app)

        app.push_screen(ModalScreen())
        await until(pilot, lambda: isinstance(app.screen, ModalScreen))
        box.post_message(ChatInput.OpenEditor())
        await pilot.pause()
        assert started == [] and any("dialog" in n for n in _notes(app))
        app.pop_screen()

        login = asyncio.Event()  # `/mcp login` waits for the browser: a suspended app would let it time out
        app.run_worker(login.wait(), group="mcp-login")
        box.clear()
        await type_and_send(pilot, "/editor y")
        await pilot.pause()
        assert box.text == "/editor y" and any("MCP login" in n for n in _notes(app))
        await pilot.press("ctrl+g")
        await pilot.pause()
        assert started == []

        login.set()
        await settled(app)
        await pilot.press("ctrl+g")
        await pilot.pause()
        assert started == ["/editor y"]
