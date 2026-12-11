"""The test helpers the plugins share."""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import pytest

from sdk.events import ToolProgress
from sdk.image_inputs import image_dimensions
from sdk.provider import Image
from sdk.testing.helpers import assert_all_gone, wait_until
from sdk.testing.image_fakes import png
from sdk.testing.tools import ProgressRecorder, make_context, make_guard


def test_png_is_a_png_of_the_requested_size() -> None:
    data = png(30, 20)
    assert data.startswith(b"\x89PNG") and data.endswith(b"IEND\xaeB`\x82")
    assert struct.unpack(">II", data[16:24]) == (30, 20)
    assert image_dimensions("png", data) == (30, 20)


def test_make_context_carries_its_arguments(tmp_path: Path) -> None:
    rec = ProgressRecorder()
    pasted = (Image("png", png(2, 2), "clipboard"),)
    guard = make_guard(tmp_path)
    ctx = make_context(tmp_path, guard=guard, progress=rec, pasted=pasted)
    assert (ctx.workspace, ctx.guard, ctx.pasted) == (tmp_path, guard, pasted)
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
