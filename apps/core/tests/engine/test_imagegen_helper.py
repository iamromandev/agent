"""run_helper: the compositing subprocess's environment, exit code, stderr, timeout and cancel (AC11, AC12)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from core.engine.guardrails.setup import Guardrails
from core.engine.imagegen import run_helper


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _script(tmp_path: Path, body: str) -> list[str]:
    path = tmp_path / "h.py"
    path.write_text(body)
    return [sys.executable, "-I", str(path)]


async def test_the_exit_code_and_stderr_come_back(tmp_path: Path) -> None:
    argv = _script(tmp_path, "import sys\nprint('boom', file=sys.stderr)\nsys.exit(3)\n")
    code, stderr = await run_helper(argv, tmp_path, Guardrails.off(tmp_path), 20)
    assert (code, stderr.strip()) == (3, b"boom")












