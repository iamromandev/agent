"""`LspServer.navigate` and `caps` against the fake server."""

from __future__ import annotations

import asyncio
import json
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


async def test_initialize_advertises_the_navigation_client_capabilities(make: Any, workspace: Path) -> None:
    server = make("pull")
    await server.navigate(workspace / "a.py", "x\n", "textDocument/definition", params(workspace), wait=3, start_wait=5)
    init = next(json.loads(x) for x in make.dump.read_text().splitlines() if json.loads(x)["method"] == "init")["params"]
    assert init["textDocument"]["definition"] and init["textDocument"]["references"] == {} and init["workspace"]["symbol"] == {}
    await server.stop()


async def test_caps_follow_the_initialize_answer(make: Any, workspace: Path) -> None:
    server = make("pull", FAKE_LSP_NONAV="def,symbols")
    await server.navigate(workspace / "a.py", "x = 1\n", "textDocument/references", params(workspace), wait=3, start_wait=5)
    assert server.caps == frozenset({"refs"})
    await server.stop()


async def test_navigate_returns_the_raw_result_and_syncs_the_text_first(make: Any, workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    nav = tmp_path / "nav.json"
    nav.write_text(json.dumps([{"uri": "file:///x", "range": {}}]))
    monkeypatch.setenv("FAKE_LSP_NAV", str(nav))
    server = make("pull")
    got = await server.navigate(workspace / "a.py", "x = 1\n", "textDocument/definition", params(workspace), wait=3, start_wait=5)
    await server.navigate(workspace / "a.py", "x = 2\n", "textDocument/definition", params(workspace), wait=3, start_wait=5)
    assert got == [{"uri": "file:///x", "range": {}}]
    seen = [json.loads(x) for x in make.dump.read_text().splitlines()]
    order = [x["method"] for x in seen if x["method"].startswith(("doc:", "nav:"))]
    assert order == ["doc:textDocument/didOpen", "nav:textDocument/definition", "doc:textDocument/didChange", "nav:textDocument/definition"]
    texts = [x["params"]["text"] for x in seen if x["method"].startswith("doc:")]
    assert texts == ["x = 1\n", "x = 2\n"]
    await server.stop()


async def test_a_server_that_does_not_answer_is_a_nav_failure_and_timed_out(make: Any, workspace: Path) -> None:
    server = make("navslow", FAKE_LSP_DELAY="5")
    got = await server.navigate(workspace / "a.py", "x\n", "textDocument/definition", params(workspace), wait=0.3, start_wait=5)
    assert got == NavFail("did not answer within 0.3 s")
    assert server.state == "timed out"
    server.kill()


async def test_an_rpc_error_is_a_nav_failure_with_its_text(make: Any, workspace: Path) -> None:
    server = make("pull", FAKE_LSP_NAVERR="1")
    got = await server.navigate(workspace / "a.py", "x\n", "textDocument/definition", params(workspace), wait=3, start_wait=5)
    assert got == NavFail("answered with an error: " + got.reason.split(": ", 1)[1]) and "nav boom" in got.reason
    await server.stop()


async def test_a_dead_server_is_not_available(make: Any, workspace: Path) -> None:
    server = make("pull")
    server.withdraw("config changed")
    got = await server.navigate(workspace / "a.py", "x\n", "textDocument/definition", params(workspace), wait=3, start_wait=5)
    assert got == NavFail("is not available: config changed")


async def test_cancel_propagates(make: Any, workspace: Path) -> None:
    server = make("navslow", FAKE_LSP_DELAY="5")
    task = asyncio.ensure_future(server.navigate(workspace / "a.py", "x\n", "textDocument/definition", params(workspace), wait=10, start_wait=5))
    await asyncio.sleep(1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    server.kill()
