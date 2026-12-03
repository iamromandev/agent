from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from collections.abc import Generator
from pathlib import Path

from core.engine.terminal.manager import Terminal, TerminalManager
from core.testing.helpers import wait_for_pids, wait_until


def _text(terminal: Terminal) -> str:
    return "\n".join(terminal.buffer.tail(100))


async def _exited(terminal: Terminal) -> None:
    await wait_until(lambda: terminal.status[0] == "exited")










# --- members of the group that outlive the leader ------------------------------------------------


@contextlib.contextmanager
def _killed_after(*files: Path) -> Generator[None]:
    """Whatever the files name is killed when the block ends, so a failing test leaks no process."""
    try:
        yield
    finally:
        for file in files:
            with contextlib.suppress(ValueError, OSError):
                os.kill(int(file.read_text().strip()), signal.SIGKILL)






# --- close keeps a terminal tracked until it is stopped ---------------------------------------------


async def test_close_all_during_a_close_still_waits_for_that_terminal(manager: TerminalManager) -> None:
    terminal = manager.start("a", "trap '' TERM; echo ready; while :; do sleep 0.1; done")
    await wait_until(lambda: "ready" in _text(terminal))
    closing = asyncio.create_task(manager.close("a"))
    await asyncio.sleep(0.05)  # the close is waiting out the grace

    assert manager.get("a") is terminal
    await manager.close_all()

    assert terminal.status[0] == "exited"
    await closing


# --- the number of terminals ---------------------------------------------------------------------








# --- a leader that does not go ----------------------------------------------------------------------


# --- jobs of the user's shell that leave its process group --------------------------------------------

_BACKGROUND_JOBS = (
    "nohup sleep 60 >/dev/null 2>&1 & echo $! > {plain}\n"
    "(trap '' HUP TERM; exec sleep 60) & echo $! > {stubborn}\n"
)


async def _start_shell_with_background_jobs(
    manager: TerminalManager, workspace: Path
) -> tuple[Terminal, list[int], tuple[Path, Path]]:
    plain, stubborn = workspace / "plain.pid", workspace / "stubborn.pid"
    terminal = manager.start("shell", None)
    terminal.write(_BACKGROUND_JOBS.format(plain=plain, stubborn=stubborn).encode())
    return terminal, await wait_for_pids(plain, stubborn), (plain, stubborn)






