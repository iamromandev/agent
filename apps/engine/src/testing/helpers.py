"""Helpers shared by the process tests: wait for a condition, check that a PID is gone."""

from __future__ import annotations

import contextlib
import multiprocessing
from collections.abc import Generator
from pathlib import Path
from typing import Any

from sdk.testing.helpers import wait_until


async def wait_for_pids(*files: Path) -> list[int]:
    await wait_until(lambda: all(f.exists() and f.read_text().strip() for f in files))
    return [int(f.read_text().strip()) for f in files]


def _hold_lock(directory: str, session_id: str, ready: Any, release: Any) -> None:  # in the spawned process
    from src.session.lock import SessionLock

    lock = SessionLock.acquire(Path(directory), session_id)
    ready.set()
    release.wait(30)
    lock.release()


@contextlib.contextmanager
def session_held_elsewhere(directory: Path, session_id: str) -> Generator[None]:
    """Another process holds the session's lock (as another agent with the session open would) until the block ends."""
    ctx = multiprocessing.get_context("spawn")
    ready, release = ctx.Event(), ctx.Event()
    proc = ctx.Process(target=_hold_lock, args=(str(directory), session_id, ready, release))
    proc.start()
    try:
        assert ready.wait(30), "the other process did not take the lock"
        yield
    finally:
        release.set()
        proc.join(10)
