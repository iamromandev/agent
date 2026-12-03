"""Launch-time resolution of the `model:` keys of custom agents (AC15, NFR3)."""

from __future__ import annotations

import asyncio
import builtins
from pathlib import Path

import pytest
from core.engine.provider.models import ModelInfo
from core.runtime import Runtime, build_runtime
from core.testing.fakes import FakeCatalog, ScriptedProvider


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


def _build(ws: Path, catalog: CountingCatalog, provider: ScriptedProvider | None = None) -> Runtime:
    rt = build_runtime(ws, {"agents"}, terminals=False, provider=provider, catalog=catalog)
    asyncio.run(rt.close())
    return rt






def test_an_injected_provider_means_no_catalog_call_and_names_as_written(ws: Path) -> None:
    _agent(ws, "a", "whatever")
    catalog = CountingCatalog(["x"])
    rt = _build(ws, catalog, ScriptedProvider([]))
    assert catalog.list_calls == 0
    assert rt.agents.by_name["a"].resolved_model == "whatever"










class _NoApprover:
    async def ask(self, request):  # pragma: no cover
        raise AssertionError
