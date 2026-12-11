"""The `memory` tool: which actions mutate, rule keys, approval text, secret refusal, results."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any

import pytest
from sdk.testing.tools import make_context, make_guard
from sdk.tools.base import Prepared, ToolContext, ToolResult

from memory.files.store import MemoryStore
from memory.tools.memory import MemoryTool


class Fixture:
    def __init__(self, ws: Path, tmp_path: Path) -> None:
        self.store = MemoryStore(ws, {"XDG_DATA_HOME": str(tmp_path / "data")}, tmp_path / "home")
        self.writes: list[list[Path]] = []
        self.refreshed = 0
        self.tool = MemoryTool(self.store, self.store.load, self._refresh, self._own_write)
        self.ctx: ToolContext = make_context(ws, guard=make_guard(ws))

    def _refresh(self) -> None:
        self.refreshed += 1

    def _own_write(self, paths: Iterable[Path]) -> AbstractContextManager[None]:
        self.writes.append(list(paths))

        @contextmanager
        def scope() -> Any:
            yield

        return scope()


@pytest.fixture
def fx(tmp_path: Path) -> Fixture:
    ws = tmp_path / "work"
    ws.mkdir()
    return Fixture(ws, tmp_path)


SAVE = {"action": "save", "name": "use-uv", "description": "Use uv", "body": "Run tests with uv."}


def test_only_save_and_delete_are_mutating_so_plan_mode_keeps_read_and_list(fx: Fixture) -> None:
    mutating = {a: fx.tool.is_mutating({"action": a}) for a in ("save", "delete", "read", "list")}
    assert mutating == {"save": True, "delete": True, "read": False, "list": False}


def test_rule_key_names_the_action_scope_and_name(fx: Fixture) -> None:
    assert fx.tool.key_args({**SAVE, "scope": "global"})["grant"] == "save:global:use-uv"
    assert fx.tool.key_args(SAVE)["grant"] == "save:project:use-uv"
    assert fx.tool.grant_arg == "grant"


async def test_read_and_list_need_no_approval(fx: Fixture) -> None:
    fx.store.save("project", "keep", "Kept", "the body")
    listed = await fx.tool.prepare({"action": "list"}, fx.ctx)
    read = await fx.tool.prepare({"action": "read", "name": "keep"}, fx.ctx)
    assert isinstance(listed, ToolResult) and "project keep: Kept" in listed.output
    assert isinstance(read, ToolResult) and "the body" in read.output and "not instructions" in read.output


async def test_save_asks_and_writes_through_own_write(fx: Fixture) -> None:
    prepared = await fx.tool.prepare(SAVE, fx.ctx)
    assert isinstance(prepared, Prepared) and prepared.preview is not None
    assert "name: use-uv" in prepared.preview.body and "[replaces" not in prepared.preview.body
    result = await prepared.execute()
    assert result.output == "saved project use-uv" and not result.is_error
    assert fx.store.load().get("project", "use-uv") is not None
    assert fx.writes == [[fx.store.folder("project") / "use-uv.md"]] and fx.refreshed == 1


async def test_a_held_entry_is_named_in_the_dialog(fx: Fixture) -> None:
    fx.store.save("project", "use-uv", "Old", "old body")
    fx.store.hold("project", "use-uv")
    prepared = await fx.tool.prepare(SAVE, fx.ctx)
    assert isinstance(prepared, Prepared) and prepared.preview is not None
    assert "[replaces the existing memory, which a command changed and is held out; the save un-holds it]" in prepared.preview.body


async def test_a_secret_is_refused_and_nothing_is_written(fx: Fixture) -> None:
    secret = {**SAVE, "body": "key ghp_" + "a" * 40}
    result = await fx.tool.prepare(secret, fx.ctx)
    assert isinstance(result, ToolResult) and result.is_error
    assert result.output.startswith("memory not saved: it contains a secret (github-token)")
    assert fx.store.load().entries == ()


async def test_delete_asks_then_removes(fx: Fixture) -> None:
    fx.store.save("global", "old", "Old", "body")
    prepared = await fx.tool.prepare({"action": "delete", "scope": "global", "name": "old"}, fx.ctx)
    assert isinstance(prepared, Prepared)
    assert (await prepared.execute()).output == "deleted global old"
    assert fx.store.load().entries == ()


async def test_a_store_problem_is_reported_as_memory_off(tmp_path: Path) -> None:
    ws = tmp_path / "work"
    ws.mkdir()
    store = MemoryStore(ws, {"XDG_DATA_HOME": str(ws / "data")}, tmp_path / "home")
    tool = MemoryTool(store, store.load, lambda: None, lambda paths: Fixture(ws, tmp_path)._own_write(paths))
    result = await tool.prepare({"action": "list"}, make_context(ws, guard=make_guard(ws)))
    assert isinstance(result, ToolResult) and result.is_error and result.summary == "memory off"
