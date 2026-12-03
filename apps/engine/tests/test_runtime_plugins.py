"""Plugin tools reach the app's main agent only (images=True), and a plugin switched off in settings is not asked."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from src.config.settings import get_settings
from src.plugins import discover
from src.runtime import Runtime, build_runtime
from src.testing.fakes import FakeCatalog, ScriptedProvider

from tests.test_plugins import Fake, ep


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _build(ws: Path, found: list, **kwargs: object) -> Runtime:
    rt = build_runtime(
        ws, set(), terminals=False, provider=ScriptedProvider([]), catalog=FakeCatalog([]), plugins_found=found, **kwargs  # ty: ignore[invalid-argument-type]
    )
    asyncio.run(rt.close())
    return rt


def _names(rt: Runtime) -> set[str]:
    return {t.name for t in rt.agent_factory(None).tools}  # ty: ignore[invalid-argument-type]


def test_plugin_tools_only_with_images(tmp_path: Path) -> None:
    found = discover([ep("p", Fake("p", ["plug_tool"]))])
    assert "plug_tool" in _names(_build(tmp_path, found, images=True))
    assert "plug_tool" not in _names(_build(tmp_path, found, images=False))


def test_project_settings_switch_a_plugin_off(tmp_path: Path) -> None:
    calls: list[str] = []
    (tmp_path / ".agent").mkdir()
    (tmp_path / ".agent" / "settings.json").write_text(json.dumps({"plugins": {"p": False}}))
    rt = _build(tmp_path, discover([ep("p", Fake("p", ["plug_tool"], calls))]), images=True)
    assert calls == [] and "plug_tool" not in _names(rt)
    assert rt.plugins.rows[0].state == "off: settings"


def test_plugin_cannot_take_any_builtin_tool_name(tmp_path: Path) -> None:
    names = ["web_fetch", "skill", "task", "memory"]
    rt = _build(tmp_path, discover([ep("p", Fake("p", names))]), images=True)
    assert rt.plugins.tools == ()
    for name in names:
        assert f"plugin p: tool {name} already exists; skipped" in rt.plugins.warnings
