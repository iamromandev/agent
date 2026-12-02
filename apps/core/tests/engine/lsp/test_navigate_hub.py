"""`LspHub.navigate`: which server answers, and the errors when none can."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Literal

import pytest
from core.engine.events import AgentEvent
from core.engine.lsp import server as server_module
from core.engine.lsp.config import LspSetup, ServerSpec, Source
from core.engine.lsp.hub import LspHub
from core.testing.lsp_fakes import fake_lsp


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.py").write_text("x = 1\n")
    return root.resolve()


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(server_module, "QUIET", 0.1)
    monkeypatch.setenv("FAKE_LSP_DUMP", str(tmp_path / "dump.jsonl"))


def pids(tmp_path: Path) -> set[int]:
    dump = tmp_path / "dump.jsonl"
    return {json.loads(x)["pid"] for x in dump.read_text().splitlines()} if dump.exists() else set()


def hub_of(tmp_path: Path, workspace: Path, *specs: tuple[str, dict[str, str], Source], wait: float = 3, active: bool = True) -> LspHub:
    (tmp_path / "bin").mkdir(exist_ok=True)
    built = tuple(
        ServerSpec(name, str(fake_lsp(tmp_path / "bin", name)), (), frozenset({".py"}), env, source) for name, env, source in specs
    )
    return LspHub(
        LspSetup(True, False, built, ()), workspace, dict(os.environ),
        project_active=lambda: active, global_active=lambda: active, wait=wait, start_wait=5, max_lines=20,
    )


def params(workspace: Path) -> dict[str, object]:
    return {"textDocument": {"uri": (workspace / "a.py").as_uri()}, "position": {"line": 0, "character": 0}}


async def nav(hub: LspHub, workspace: Path, action: Literal["def", "refs", "symbols"] = "def", name: str = "a.py") -> tuple[str, object] | str:
    events: list[AgentEvent] = []
    method = "textDocument/definition" if action == "def" else "textDocument/references"
    return await hub.navigate(action, workspace / name, "x = 1\n", method, params(workspace), events.append)


async def test_the_first_server_in_table_order_that_has_the_capability_answers(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    nav_file = tmp_path / "nav.json"
    nav_file.write_text('["hit"]')
    monkeypatch.setenv("FAKE_LSP_NAV", str(nav_file))
    hub = hub_of(tmp_path, workspace, ("first", {"FAKE_LSP_NONAV": "def"}, "global"), ("second", {}, "global"))
    assert await nav(hub, workspace) == ("second", ["hit"])
    assert await nav(hub, workspace, "refs") == ("first", ["hit"])
    await hub.close()


async def test_candidates_without_the_capability_and_unknown_extensions_have_their_own_errors(tmp_path: Path, workspace: Path) -> None:
    hub = hub_of(tmp_path, workspace, ("ty", {"FAKE_LSP_NONAV": "refs"}, "global"))
    assert await nav(hub, workspace, "refs") == "no language server for .py supports references"
    assert await nav(hub, workspace, "def", "x.zz") == "no language server for .zz"
    await hub.close()


async def test_an_untrusted_server_is_reported_and_never_spawned(tmp_path: Path, workspace: Path) -> None:
    hub = hub_of(tmp_path, workspace, ("ty", {}, "project"), active=False)
    assert await nav(hub, workspace) == "ty is not available: untrusted"
    assert pids(tmp_path) == set()


async def test_a_withdrawn_server_is_reported_with_its_reason(tmp_path: Path, workspace: Path) -> None:
    hub = hub_of(tmp_path, workspace, ("ty", {}, "global"))
    hub.withdraw(["ty"], "config changed")
    assert await nav(hub, workspace) == "ty is not available: config changed"
    assert pids(tmp_path) == set()


async def test_a_slow_server_gives_the_timeout_text_and_one_warning(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_LSP_MODE", "navslow")
    monkeypatch.setenv("FAKE_LSP_DELAY", "5")
    hub = hub_of(tmp_path, workspace, ("ty", {}, "global"), wait=0.3)
    events: list[AgentEvent] = []
    got = await hub.navigate("def", workspace / "a.py", "x\n", "textDocument/definition", params(workspace), events.append)
    assert got == "ty did not answer within 0.3 s"
    assert [e.text for e in events if hasattr(e, "text")] == ["lsp ty: did not answer within 0.3 s"]  # type: ignore[attr-defined]
    hub.kill_all()


async def test_an_rpc_error_reads_as_the_server_answering_with_an_error(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_LSP_NAVERR", "1")
    hub = hub_of(tmp_path, workspace, ("ty", {}, "global"))
    assert await nav(hub, workspace) == "ty answered with an error: " + "{'code': -32603, 'message': 'nav boom'}"
    await hub.close()


async def sym_nav(hub: LspHub, emit: object = None) -> tuple[str, object] | str:
    events: list[AgentEvent] = []
    return await hub.navigate("symbols", None, None, "workspace/symbol", {"query": "Foo"}, events.append)


async def test_symbols_go_to_the_first_server_that_has_the_capability_without_a_file(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    nav_file = tmp_path / "nav.json"
    nav_file.write_text('["sym"]')
    monkeypatch.setenv("FAKE_LSP_NAV", str(nav_file))
    hub = hub_of(tmp_path, workspace, ("first", {"FAKE_LSP_NONAV": "symbols"}, "global"), ("second", {}, "global"))
    assert await sym_nav(hub) == ("second", ["sym"])
    await hub.close()


async def test_symbols_without_a_capable_server_or_with_an_untrusted_one(tmp_path: Path, workspace: Path) -> None:
    hub = hub_of(tmp_path, workspace, ("ty", {"FAKE_LSP_NONAV": "symbols"}, "global"))
    assert await sym_nav(hub) == "no language server supports symbols"
    await hub.close()
    assert await sym_nav(hub_of(tmp_path, workspace)) == "no language server supports symbols"
    gone = hub_of(tmp_path, workspace, ("ty", {}, "project"), active=False)
    assert await sym_nav(gone) == "ty is not available: untrusted"


async def test_an_idle_server_is_not_started_when_the_index_has_no_file_for_it(tmp_path: Path, workspace: Path) -> None:
    hub = hub_of(tmp_path, workspace, ("ty", {}, "global"))
    hub.files = lambda: ["README.md"]
    assert await sym_nav(hub) == "no language server supports symbols"
    assert pids(tmp_path) == set()
    hub.files = lambda: ["README.md", "pkg/a.py"]
    assert await sym_nav(hub) == ("ty", [])
    hub.files = lambda: None  # an index that is not built yet: start anyway
    assert await sym_nav(hub) == ("ty", [])
    await hub.close()


async def test_concurrent_calls_share_one_process(tmp_path: Path, workspace: Path) -> None:
    hub = hub_of(tmp_path, workspace, ("ty", {}, "global"))
    got = await asyncio.gather(nav(hub, workspace), nav(hub, workspace, "refs"))
    assert got == [("ty", []), ("ty", [])] and len(pids(tmp_path)) == 1
    await hub.close()
