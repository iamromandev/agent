"""Running `agent acp`: the protocol on stdin and stdout until the editor closes it, then a shutdown with a deadline."""

from __future__ import annotations

import asyncio
import importlib.metadata
import logging
import os
import signal
import threading
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from engine.acp.stdio import claim_stdio, open_streams

if TYPE_CHECKING:
    from engine.acp.agent import AcpAgent
    from engine.mcp.config import ServerConfig
    from engine.runtime import Runtime

EXIT_WAIT = 4.5  # seconds after the end of input (or a signal) by which the process is gone, whatever still runs


def runtime(
    cwd: Path,
    model: str | None = None,
    *,
    ask_user: bool = False,
    client_servers: Sequence[ServerConfig] = (),
    **seams: Any,
) -> Runtime:
    """One chat's runtime: with the `ask_user` tool when the editor can show its form, and with the MCP servers the
    editor passed. `seams` are the fakes of a test."""
    from engine.commands.builtins import BUILTINS
    from engine.runtime import build_runtime

    return build_runtime(
        cwd,
        BUILTINS,
        model=model,
        terminals=False,
        checkpoints=False,
        images=True,
        tasks=False,
        memory=True,
        lsp=False,
        ask_user=ask_user,
        client_servers=client_servers,
        **seams,
    )


class NotPipes(Exception):
    """stdin or stdout is something asyncio cannot serve."""


def _report(_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
    """An error nobody handled: its type only. Its text, its traceback and asyncio's own message (which shows a
    callback's arguments) can hold a secret."""
    from engine.acp.session import log

    log(f"unexpected error ({type(context.get('exception')).__name__})")


def _give_up(agent: AcpAgent) -> None:
    """In a thread of its own, so nothing that hangs can hold it up: `asyncio.run` waits for running threads."""
    killing = threading.Thread(target=agent.kill, daemon=True)  # it writes to the disk last, which may hang too
    killing.start()
    killing.join(0.3)
    os._exit(0)


async def _serve(agent: AcpAgent, in_fd: int, out_fd: int, deadline: threading.Timer) -> None:
    from engine.acp.agent import connect

    loop = asyncio.get_running_loop()
    loop.set_exception_handler(_report)
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    try:
        reader, writer = await open_streams(in_fd, out_fd)
    except ValueError:
        raise NotPipes from None
    connection = connect(agent, writer, reader, listening=False)
    listening = loop.create_task(connection.main_loop())
    stopping = loop.create_task(stop.wait())
    await asyncio.wait({listening, stopping}, return_when=asyncio.FIRST_COMPLETED)
    deadline.start()
    await agent.close()
    for task in (listening, stopping):
        task.cancel()
    await asyncio.gather(listening, stopping, return_exceptions=True)
    await connection.close()


def serve(model: str | None = None, *, factory: Callable[..., Runtime] | None = None) -> int:
    """Serve until the editor closes stdin (or SIGTERM or SIGINT); returns the exit code. `factory` replaces the
    runtime of a chat (for tests)."""
    fds = claim_stdio()
    logging.getLogger().addHandler(logging.NullHandler())  # Python's fallback handler would print other libraries' errors
    from engine.acp.agent import AcpAgent
    from engine.acp.session import log

    agent = AcpAgent(factory or partial(runtime, model=model), version=importlib.metadata.version("agent-engine"))
    deadline = threading.Timer(EXIT_WAIT, _give_up, (agent,))
    deadline.daemon = True
    try:
        asyncio.run(_serve(agent, *fds, deadline))
    except NotPipes:
        log("stdin and stdout must be pipes: an editor starts this command")
        return 1
    except Exception as exc:  # no traceback: it can hold a secret
        log(f"stopped by an unexpected error ({type(exc).__name__})")
        return 1
    finally:
        deadline.cancel()
    return 0
