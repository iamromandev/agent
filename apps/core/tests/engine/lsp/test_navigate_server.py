"""`LspServer.navigate` and `caps` against the fake server."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from core.engine.lsp.config import ServerSpec
from core.engine.lsp.server import LspServer, NavFail
from core.testing.lsp_fakes import fake_lsp


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.py").write_text("x = 1\n")
    return root.resolve()


class Built:
    def __init__(self, build: Callable[..., LspServer], dump: Path) -> None:
        self.build, self.dump = build, dump

    def __call__(self, mode: str = "pull", **env: str) -> LspServer:
        return self.build(mode, **env)


@pytest.fixture
def make(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    made: list[LspServer] = []
    dump = tmp_path / "dump.jsonl"
    monkeypatch.setenv("FAKE_LSP_DUMP", str(dump))

    def build(mode: str = "pull", **env: str) -> LspServer:
        monkeypatch.setenv("FAKE_LSP_MODE", mode)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        spec = ServerSpec("ty", str(fake_lsp(tmp_path, "ty")), (), frozenset({".py"}), {}, "global")
        found = LspServer(spec, workspace, dict(os.environ))
        made.append(found)
        return found

    yield Built(build, dump)
    for found in made:
        found.kill()


def params(workspace: Path) -> dict[str, Any]:
    return {"textDocument": {"uri": (workspace / "a.py").as_uri()}, "position": {"line": 0, "character": 0}}










async def test_an_rpc_error_is_a_nav_failure_with_its_text(make: Any, workspace: Path) -> None:
    server = make("pull", FAKE_LSP_NAVERR="1")
    got = await server.navigate(workspace / "a.py", "x\n", "textDocument/definition", params(workspace), wait=3, start_wait=5)
    assert got == NavFail("answered with an error: " + got.reason.split(": ", 1)[1]) and "nav boom" in got.reason
    await server.stop()




