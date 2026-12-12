"""Run a helper process the way the media tools do: filtered environment, own process group, bounded stderr.

UI-free and stdlib only. The MCP servers use `run_helper` for their own helpers and ffmpeg.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from asyncio.subprocess import DEVNULL, PIPE
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from sdk.env import child_environment
from sdk.process import kill_group
from sdk.text import escape

if TYPE_CHECKING:
    from sdk.guardrails.setup import Guardrails

PROGRESS_TICK = 0.25  # seconds between progress lines
_KEEP = 64 * 1024  # of stderr: the rest is read and dropped so the child never blocks
STDERR_LINES, STDERR_CHARS = 20, 2000
_PROGRESS = re.compile(r"it/s|s/it|%\|")


class ImageGenError(Exception):
    """The one-line reason a generation failed, as the model sees it."""


def tail(raw: bytes) -> str:
    """The last lines of stderr that carry information: tqdm progress is dropped, `\\r` splits lines."""
    text = raw.decode("utf-8", errors="replace")
    lines = [line.strip() for line in re.split(r"[\r\n]", text)]
    lines = [line for line in lines if line and not _PROGRESS.search(line)]
    return escape("\n".join(lines[-STDERR_LINES:]))[-STDERR_CHARS:]




async def run_helper(
    argv: list[str],
    cwd: Path,
    guard: Guardrails,
    timeout: float | None,
    on_start: Callable[[int], None] | None = None,
    who: str = "the compositing helper",
    env_extra: Mapping[str, str] | None = None,
) -> tuple[int, bytes]:
    """Run a helper process like mflux: filtered environment, its own process group, no stdin or
    stdout. Returns (exit code, the end of stderr); kills the group on timeout (`ImageGenError`) and on cancel."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=cwd,
            stdin=DEVNULL,
            stdout=DEVNULL,
            stderr=PIPE,
            start_new_session=True,
            env={**guard.env.filter(child_environment()), **(env_extra or {})},
        )
    except OSError as exc:
        raise ImageGenError(f"Could not start {who}: {escape(str(exc))}") from exc
    if on_start is not None:
        with contextlib.suppress(Exception):
            on_start(proc.pid)
    kept = bytearray()

    async def drain() -> None:
        assert proc.stderr is not None
        while chunk := await proc.stderr.read(65_536):
            kept.extend(chunk)
            if len(kept) > _KEEP:
                del kept[: len(kept) - _KEEP]
        await proc.wait()

    try:
        await asyncio.wait_for(drain(), timeout)
    except TimeoutError:
        await kill_group(proc)
        raise ImageGenError(f"timed out after {timeout:g} s") from None
    except BaseException:
        await kill_group(proc)
        raise
    assert proc.returncode is not None
    return proc.returncode, bytes(kept)
