"""The workflows plugin is a regular dependency of the CLI: a real launch finds it through its entry point, and it
leaves the project's trust hash alone."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest
from engine.config.settings import get_settings
from engine.info import plugins_summary
from engine.permissions.setup import plugin_trust_bytes
from engine.plugins import discover, trust_contributions
from engine.runtime import build_runtime
from engine.testing.fakes import FakeCatalog, ScriptedProvider

pytest.importorskip("workflows_plugin")
from workflows_plugin.main import WorkflowsPlugin
from workflows_plugin.recipes.loader import builtin_dir


def test_plugins_lists_the_workflows_plugin_as_installed_and_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    get_settings.cache_clear()
    rt = build_runtime(
        tmp_path, set(), terminals=False, images=True, provider=ScriptedProvider([]), catalog=FakeCatalog([])
    )
    asyncio.run(rt.close())
    get_settings.cache_clear()
    lines = plugins_summary(rt.plugins).splitlines()
    assert "workflows (installed) loaded" in lines
    assert "  /workflow" in lines


def test_the_project_trust_hash_is_what_it_is_without_the_plugin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: the plugin adding a project item or evidence, which would make every project ask for trust again.
    config = tmp_path / "cfg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    (config / "agent" / "workflows").mkdir(parents=True)
    (config / "agent" / "workflows" / "gw.json").write_bytes((builtin_dir() / "reel.json").read_bytes())
    project = tmp_path / "ws"
    (project / ".agent" / "workflows").mkdir(parents=True)
    (project / ".agent" / "workflows" / "pw.json").write_bytes((builtin_dir() / "reel.json").read_bytes())
    assert os.environ["XDG_CONFIG_HOME"] == str(config)
    found = discover([type("EP", (), {"name": "workflows", "load": staticmethod(WorkflowsPlugin), "dist": None})()])

    contributions, failed, said = trust_contributions(found, {}, {"permissions": {"allow": ["bash(ls)"]}}, project, frozenset())

    assert failed == {} and said == []
    assert [name for name, _ in contributions] == ["workflows"]  # the global recipe is listed ...
    assert contributions[0][1].project is None
    assert plugin_trust_bytes(contributions) == b""  # ... and adds nothing to what a project's trust hashes
    assert json.dumps(contributions[0][1].global_items.lines) == '["workflow gw"]'  # ty: ignore[unresolved-attribute]
