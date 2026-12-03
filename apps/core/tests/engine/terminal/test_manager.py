from __future__ import annotations

import asyncio

from core.engine.terminal.manager import Terminal, TerminalManager
from core.testing.helpers import wait_until


def _text(terminal: Terminal) -> str:
    return "\n".join(terminal.buffer.tail(100))


# --- members of the group that outlive the leader ------------------------------------------------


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
