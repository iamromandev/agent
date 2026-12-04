"""The format plugin is a regular dependency of the CLI: a real launch finds it, asks the trust it needs through the
engine and hashes the project settings plus the plugin's record, and its gate follows that trust."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from format_plugin.plugin import FormatPlugin
from format_plugin.testing import fake_formatter
from src.config.settings import get_settings
from src.mcp.trust import TrustStore, trust_store_path
from src.permissions.config import project_settings_path
from src.permissions.setup import plugin_trust_bytes
from src.plugins import discover, trust_items_of
from src.runtime import Runtime, build_runtime
from src.testing.fakes import FakeCatalog, ScriptedProvider


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    (tmp_path / "emptybin").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "emptybin"))  # no real formatter takes part
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _launch(workspace: Path, program: Path) -> tuple[Runtime, bytes]:
    (workspace / ".agent").mkdir(parents=True)
    raw = json.dumps({"format": {"servers": {"fmt": {"command": str(program), "args": ["{file}"], "extensions": [".txt"]}}}}).encode()
    project_settings_path(workspace).write_bytes(raw)
    found = discover([SimpleNamespace(name="format", load=FormatPlugin, dist=SimpleNamespace(name="agent-plugin-format"))])
    rt = build_runtime(
        workspace, set(), terminals=False, images=True, provider=ScriptedProvider([]), catalog=FakeCatalog([]), plugins_found=found
    )
    asyncio.run(rt.close())
    return rt, raw


def test_the_real_plugin_is_installed_and_found_by_its_entry_point() -> None:
    names = {getattr(plugin, "name", None) for _, plugin in discover()}
    assert "format" in names


def test_a_project_formatter_waits_for_trust_lists_its_line_and_is_hashed_with_the_plugin_record(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    program = fake_formatter(tmp_path, "fmt")
    rt, raw = _launch(workspace, program)

    assert not rt.permissions.rules.project_trusted and rt.permissions.rules.pending_trust
    [items] = trust_items_of(rt.permissions.plugin_trust, "project")
    assert items.lines == (f"format fmt: {program} '{{file}}'",) and items.plural == "formatters"
    assert items.header.startswith(".agent/settings.json in this folder wants to run these formatters")
    plugin = next(p for name, p in rt.plugins.active if name == "format")
    assert plugin.summary().splitlines()[0] == "fmt (project) off: untrusted  .txt"

    rt.permissions.rules.trust_project()  # what a yes to the prompt does

    store = TrustStore(trust_store_path(name="permission-trust.json"))
    assert store.is_trusted(workspace.resolve(), raw + plugin_trust_bytes(rt.permissions.plugin_trust))
    assert not store.is_trusted(workspace.resolve(), raw)  # the record is part of what was trusted
    assert plugin.summary().splitlines()[0] == "fmt (project) found  .txt"


def test_the_same_project_keeps_its_trust_under_another_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: the trust hash held the PATH-resolved program, so a daemon or shell with another PATH asked again.
    workspace = tmp_path / "ws"
    (workspace / ".agent").mkdir(parents=True)
    raw = json.dumps({"format": {"servers": {"ruff": {"command": "ruff", "args": ["{file}"], "extensions": [".py"]}}}}).encode()
    project_settings_path(workspace).write_bytes(raw)
    found = discover([SimpleNamespace(name="format", load=FormatPlugin, dist=SimpleNamespace(name="agent-plugin-format"))])

    def launch(path_folder: str) -> Runtime:
        fake_formatter(tmp_path / path_folder, "ruff")
        monkeypatch.setenv("PATH", str(tmp_path / path_folder))
        rt = build_runtime(
            workspace, set(), terminals=False, images=True, provider=ScriptedProvider([]), catalog=FakeCatalog([]), plugins_found=found
        )
        asyncio.run(rt.close())
        return rt

    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    first = launch("one")
    first.permissions.rules.trust_project()
    second = launch("two")

    assert plugin_trust_bytes(first.permissions.plugin_trust) == plugin_trust_bytes(second.permissions.plugin_trust)
    assert second.permissions.rules.project_trusted
