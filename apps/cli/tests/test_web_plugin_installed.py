"""The web plugin is a regular dependency of the CLI: a real launch finds it through its entry point."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from engine.config.settings import get_settings
from engine.info import plugins_summary
from engine.runtime import build_runtime
from engine.testing.fakes import FakeCatalog, ScriptedProvider

pytest.importorskip("web")


def test_plugins_lists_the_web_plugin_as_installed_and_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.delenv("AGENT_SEARCH_URL", raising=False)
    get_settings.cache_clear()
    rt = build_runtime(
        tmp_path, set(), terminals=False, images=True, provider=ScriptedProvider([]), catalog=FakeCatalog([])
    )
    asyncio.run(rt.close())
    get_settings.cache_clear()
    lines = plugins_summary(rt.plugins).splitlines()
    assert "web (installed) loaded" in lines
    assert "  web_fetch" in lines
