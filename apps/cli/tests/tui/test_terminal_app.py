"""The terminal pane inside the app: its key, key routing to a focused terminal, and cleanup on quit."""

from __future__ import annotations

import asyncio
import fcntl
import struct
import termios
from collections.abc import Iterator
from pathlib import Path

import pytest
from core.engine.terminal.manager import Terminal, TerminalManager
from core.testing.helpers import assert_all_gone, wait_for_pids
from src.tui.app import AgentApp
from src.tui.widgets.terminal import TerminalPane, TerminalView
from src.tui.widgets.transcript import NoticeEntry
from textual.pilot import Pilot

from tests.tui.conftest import AppFactory, type_and_send, until


def pane_of(app: AgentApp) -> TerminalPane:
    return app.query_one(TerminalPane)




@pytest.fixture
def actions(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Record the app actions that must not fire while a terminal has focus."""
    fired: list[str] = []
    for name in ("action_toggle_mode", "action_interrupt_turn", "action_interrupt_or_quit"):
        monkeypatch.setattr(AgentApp, name, lambda self, name=name: fired.append(name))
    yield fired


def _chain(workspace: Path, name: str) -> str:
    """A command that records its PID and its child's, and waits on it."""
    return f"sh -c 'sleep 1000 & echo $! > {workspace}/{name}.child; echo $$ > {workspace}/{name}.pid; wait'"


async def _start_chains(manager: TerminalManager, workspace: Path) -> list[int]:
    manager.start("one", _chain(workspace, "one"))
    manager.start("two", _chain(workspace, "two"))
    files = [workspace / f"{n}.{kind}" for n in ("one", "two") for kind in ("pid", "child")]
    return await wait_for_pids(*files)


async def test_quitting_with_slash_quit_leaves_no_terminal_process(
    make_app: AppFactory, terminal_manager: TerminalManager, tmp_path: Path
) -> None:
    app = make_app(terminals=terminal_manager)
    async with app.run_test() as pilot:
        pids = await _start_chains(terminal_manager, tmp_path)

        await type_and_send(pilot, "/quit")

    await assert_all_gone(*pids)
    assert terminal_manager.names() == []


def winsize(terminal: Terminal) -> tuple[int, int]:
    """The (rows, columns) the pty is set to."""
    rows, cols, *_ = struct.unpack("HHHH", fcntl.ioctl(terminal.process.fd, termios.TIOCGWINSZ, b"\0" * 8))
    return rows, cols




async def _open(app: AgentApp, pilot: Pilot, manager: TerminalManager, *commands: str) -> list[Terminal]:
    """Start a terminal per command (named t1, t2, ...), show the pane and wait for every tab."""
    terminals = [manager.start(f"t{i}", command) for i, command in enumerate(commands, 1)]
    await pilot.press("ctrl+t")
    await until(pilot, lambda: isinstance(app.focused, TerminalView))
    await until(pilot, lambda: all(pane_of(app).title(t.name) is not None for t in terminals))
    return terminals




async def test_switching_tabs_from_a_terminal_moves_focus_to_the_view_of_the_new_tab(
    make_app: AppFactory, terminal_manager: TerminalManager
) -> None:
    app = make_app(terminals=terminal_manager)
    async with app.run_test() as pilot:
        await _open(app, pilot, terminal_manager, "cat -v", "cat -v")
        pane = pane_of(app)
        await until(pilot, lambda: pane.active_name == "t2" and pane.view("t2") is app.focused)

        await pilot.press("ctrl+pagedown")  # wraps to the first

        await until(pilot, lambda: pane.active_name == "t1" and app.focused is pane.view("t1"))
        await pilot.press(*"x")  # typed into the first terminal
        t1, t2 = terminal_manager.get("t1"), terminal_manager.get("t2")
        assert t1 is not None and t2 is not None
        await until(pilot, lambda: "x" in t1.buffer.tail(3))
        assert "x" not in t2.buffer.tail(3)






async def test_a_burst_of_ctrl_w_closes_only_the_exited_tab_not_the_running_one_behind_it(
    make_app: AppFactory, terminal_manager: TerminalManager
) -> None:
    app = make_app(terminals=terminal_manager)
    async with app.run_test() as pilot:
        t1, _ = await _open(app, pilot, terminal_manager, "sleep 30", "exit 3")
        pane = pane_of(app)
        await until(pilot, lambda: pane.title("t2") == "t2 ✗ exited 3")
        await until(pilot, lambda: pane.active_name == "t2" and app.focused is pane.view("t2"))

        for _ in range(6):  # keys a few ms apart, as a held key repeats
            app.simulate_key("ctrl+w")
            await asyncio.sleep(0.004)
        await until(pilot, lambda: pane.view("t2") is None)
        await pilot.pause(0.3)

        assert terminal_manager.names() == ["t1"]
        assert t1.status == ("running", None)
        assert pane.view("t1") is not None






def _notices(app: AgentApp) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


async def test_no_announcement_when_the_pane_is_shown_or_the_user_opens_it_with_ctrl_t(
    make_app: AppFactory, terminal_manager: TerminalManager
) -> None:
    app = make_app(terminals=terminal_manager)
    async with app.run_test() as pilot:
        await pilot.press("ctrl+t")  # starts the shell and shows the pane
        await until(pilot, lambda: isinstance(app.focused, TerminalView))
        terminal_manager.start("api", "sleep 30")  # the pane is shown now
        await until(pilot, lambda: pane_of(app).title("api") is not None)
        await pilot.pause(0.1)

        assert not any("started" in n for n in _notices(app))
