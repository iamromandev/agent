"""The protocol's ends of stdin and stdout, taken away from everything else in the process."""

from __future__ import annotations

import asyncio
import contextlib
import os
import stat
import sys

LINE_LIMIT = 50 * 1024 * 1024  # bytes of one message: a prompt can hold whole files


def claim_stdio() -> tuple[int, int]:
    """Keep stdin and stdout for the protocol: `(in_fd, out_fd)`, not inherited by child processes. From here fd 0 is
    `/dev/null` and fd 1 is stderr, so a stray `print` or a child process can neither write to the stream nor read
    from it. Called before anything that may print is imported."""
    with contextlib.suppress(Exception):
        sys.stdout.flush()
    in_fd, out_fd = os.dup(0), os.dup(1)  # `dup` makes them non-inheritable
    null = os.open(os.devnull, os.O_RDONLY)
    try:
        os.dup2(null, 0)
    finally:
        os.close(null)
    os.dup2(2, 1)
    return in_fd, out_fd


async def open_streams(in_fd: int, out_fd: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """The claimed descriptors as asyncio streams. `ValueError` when one is a file or `/dev/null`: an editor uses pipes,
    and asyncio cannot wait for anything else (on macOS it would hang instead of saying so)."""
    kind = os.fstat(in_fd).st_mode
    if not (stat.S_ISFIFO(kind) or stat.S_ISSOCK(kind) or os.isatty(in_fd)):
        raise ValueError("stdin is not a pipe")
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=LINE_LIMIT)
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), os.fdopen(in_fd, "rb", buffering=0))
    transport, protocol = await loop.connect_write_pipe(
        lambda: asyncio.StreamReaderProtocol(asyncio.StreamReader()), os.fdopen(out_fd, "wb", buffering=0)
    )
    return reader, asyncio.StreamWriter(transport, protocol, None, loop)
