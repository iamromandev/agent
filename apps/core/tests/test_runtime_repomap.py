"""Who gets the repo map: the app's main agent (images=True) with a share above 0, nobody else (R9)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from core.config.settings import get_settings
from core.runtime import Runtime, build_runtime
from core.testing.fakes import FakeCatalog, RecordingApprover, ScriptedProvider


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _runtime(tmp_path: Path, *, images: bool) -> Runtime:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    return build_runtime(ws, set(), terminals=False, provider=ScriptedProvider([]), catalog=FakeCatalog([]), images=images)


def test_the_app_gets_a_repo_map_and_a_runtime_without_images_does_not(tmp_path: Path) -> None:
    rt = _runtime(tmp_path, images=True)
    assert rt.repomap is not None and rt.agent_factory(RecordingApprover()).repomap is rt.repomap
    assert _runtime(tmp_path, images=False).repomap is None


def test_share_zero_turns_the_repo_map_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_REPOMAP_SHARE", "0")
    get_settings.cache_clear()
    rt = _runtime(tmp_path, images=True)
    assert rt.repomap is None and rt.agent_factory(RecordingApprover()).repomap is None
