"""Helpers shared by the process tests: wait for a condition, check that a PID is gone."""

from __future__ import annotations

from pathlib import Path

from sdk.testing.helpers import wait_until


async def wait_for_pids(*files: Path) -> list[int]:
    await wait_until(lambda: all(f.exists() and f.read_text().strip() for f in files))
    return [int(f.read_text().strip()) for f in files]
