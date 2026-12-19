"""The test helpers the suites share."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from sdk.events import ToolProgress
from sdk.testing.helpers import assert_all_gone, wait_until
from sdk.testing.tools import ProgressRecorder, make_context, make_guard


def test_make_context_carries_its_arguments(tmp_path: Path) -> None:
    rec = ProgressRecorder()
    guard = make_guard(tmp_path)
    ctx = make_context(tmp_path, guard=guard, progress=rec)
    assert (ctx.workspace, ctx.guard) == (tmp_path, guard)
    assert ctx.progress is not None
    ctx.progress(ToolProgress("a"))
    assert rec.events == [ToolProgress("a")]


def test_make_guard_protects_env_files(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    assert make_guard(root).paths.is_protected(root / ".env")
    assert not make_guard(root).paths.is_protected(root / "a.txt")


async def test_wait_until_times_out_and_assert_all_gone_checks_pids() -> None:
    with pytest.raises(AssertionError, match="not reached"):
        await wait_until(lambda: False, timeout=0.05)
    proc = subprocess.Popen(["true"])
    proc.wait()
    await assert_all_gone(proc.pid)
