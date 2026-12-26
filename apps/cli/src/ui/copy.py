"""The clipboard: macOS's own command, or the terminal's escape sequence."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import os
from collections.abc import Mapping

MAX_BYTES = 1024 * 1024
PBCOPY = "/usr/bin/pbcopy"
TIMEOUT = 2.0  # seconds the command gets


class CopyError(Exception):
    pass


def uses_pbcopy(env: Mapping[str, str], platform: str) -> bool:
    """A local macOS terminal. Over SSH the command would fill the clipboard of the wrong machine."""
    return platform == "darwin" and not (env.get("SSH_CONNECTION") or env.get("SSH_TTY"))


def osc52(text: str) -> str:
    """The terminal's clipboard sequence. The text is base64, so nothing in it can end the sequence."""
    return f"\x1b]52;c;{base64.b64encode(text.encode('utf-8', 'replace')).decode('ascii')}\x07"


async def pbcopy(text: str) -> None:
    """Hand `text` to the copy command on its standard input: never an argument, a shell or a file."""
    env = {key: value for key, value in os.environ.items() if key != "LC_ALL"}  # it would override LC_CTYPE
    try:
        process = await asyncio.create_subprocess_exec(
            PBCOPY,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            env={**env, "LC_CTYPE": "UTF-8"},
        )
    except OSError:
        raise CopyError("the copy command could not be started") from None
    try:
        async with asyncio.timeout(TIMEOUT):
            await process.communicate(text.encode("utf-8", "replace"))
    except TimeoutError:
        raise CopyError("the copy command did not finish") from None
    finally:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
    if process.returncode != 0:
        raise CopyError("the copy command failed")
