"""The language-server client against the fake server in each mode."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from core.engine.lsp import server as server_module
from core.engine.lsp.config import ServerSpec
from core.engine.lsp.server import LspServer
from core.testing.helpers import assert_all_gone
from core.testing.lsp_fakes import fake_lsp


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.py").write_text("x = 1\n")
    return root.resolve()


@pytest.fixture(autouse=True)
def _quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_module, "QUIET", 0.1)


class Maker:
    def __init__(self, tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.tmp_path, self.workspace, self.monkeypatch = tmp_path, workspace, monkeypatch
        self.made: list[LspServer] = []
        self.dump = tmp_path / "dump.jsonl"
        monkeypatch.setenv("FAKE_LSP_DUMP", str(self.dump))

    def __call__(self, mode: str, **env: str) -> LspServer:
        self.monkeypatch.setenv("FAKE_LSP_MODE", mode)
        for key, value in env.items():
            self.monkeypatch.setenv(key, value)
        exe = fake_lsp(self.tmp_path, "ty")
        spec = ServerSpec("ty", str(exe), (), frozenset({".py"}), {}, "global")
        found = LspServer(spec, self.workspace, dict(os.environ))
        self.made.append(found)
        return found


@pytest.fixture
def make(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Maker]:
    maker = Maker(tmp_path, workspace, monkeypatch)
    yield maker
    for found in maker.made:
        found.kill()


def lines(dump: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in dump.read_text().splitlines()]










@pytest.mark.parametrize("mode", ["crash"])
async def test_a_bad_server_is_exited_and_never_restarted(make: Maker, workspace: Path, mode: str) -> None:
    server = make(mode)
    assert await server.diagnostics(workspace / "a.py", "x\n", wait=1, start_wait=5) is None
    assert server.state == "exited" and server.reason is not None and server.reason.startswith("exited (code ")
    before = len(lines(make.dump))
    assert await server.diagnostics(workspace / "a.py", "y\n", wait=1, start_wait=5) is None
    assert len(lines(make.dump)) == before  # no new process, nothing sent


























async def test_withdraw_while_the_process_is_still_spawning_leaves_no_process_and_no_exited_reason(
    make: Maker, workspace: Path
) -> None:
    server = make("pull")
    task = asyncio.ensure_future(server.diagnostics(workspace / "a.py", "x\n", wait=3, start_wait=5))
    await asyncio.sleep(0)  # the spawn has begun, not finished: there is no process group to kill yet
    server.withdraw("config changed")
    assert await task is None
    assert server._proc is not None
    await assert_all_gone(server._proc.pid)  # before any close(): the start itself killed it
    assert (server.state, server.reason) == ("off", "config changed")






