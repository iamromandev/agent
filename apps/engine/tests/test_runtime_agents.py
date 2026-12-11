"""Launch-time resolution of the `model:` keys of custom agents (AC15, NFR3)."""

from __future__ import annotations

import asyncio
import builtins
from pathlib import Path

import pytest
from sdk.models import ModelInfo

from engine.runtime import build_runtime
from engine.testing.fakes import FakeCatalog


class CountingCatalog(FakeCatalog):
    def __init__(self, *args, list_delay: float = 0.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.list_calls = 0
        self.list_delay = list_delay

    async def list(self) -> builtins.list[ModelInfo]:
        self.list_calls += 1
        if self.list_delay:
            await asyncio.sleep(self.list_delay)
        return await super().list()


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    folder = tmp_path / "ws"
    (folder / ".agent" / "agents").mkdir(parents=True)
    return folder


def _agent(ws: Path, name: str, model: str | None) -> None:
    line = f"model: {model}\n" if model is not None else ""
    (ws / ".agent" / "agents" / f"{name}.md").write_text(f"---\ndescription: d\n{line}---\nbody\n")


def test_a_provider_model_the_provider_does_not_list_is_a_warning_and_the_session_model_is_used(ws: Path, tmp_path: Path) -> None:
    # Bug caught: `model: fake/zzz` is checked against Ollama's list (a false "not installed" for a good name) or
    # taken as written (a name the provider does not have is pinned and fails at the first child request).
    import json

    from engine.config.settings import get_settings
    from engine.permissions.config import global_settings_path
    from tests.fixtures.openai_server import serve_openai

    with serve_openai() as fake:
        path = global_settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"providers": {"fake": {"baseURL": fake.url}}}))
        _agent(ws, "good", "fake/m1")
        _agent(ws, "bad", "fake/zzz")
        get_settings.cache_clear()
        rt = build_runtime(ws, set(), terminals=False, catalog=CountingCatalog(["x"]), plugins_found=[])
        asyncio.run(rt.close())
    assert rt.agents.by_name["good"].resolved_model == "fake/m1"
    assert rt.agents.by_name["bad"].resolved_model is None
    assert any("fake/zzz" in w and "not installed" in w for w in rt.agents.warnings)
