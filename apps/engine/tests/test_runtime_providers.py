"""Launch wiring of the providers: routing of the launch model, warnings, held providers, no needless requests,
secret names in the guardrails (AC4, AC6, AC16, AC18, NFR1, NFR7)."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from engine.config.settings import get_settings
from engine.permissions.config import global_settings_path
from engine.runtime import Runtime, build_runtime
from engine.testing.fakes import FakeCatalog
from tests.fixtures.openai_server import FakeOpenAI, serve_openai

DEFAULT = "qwen2.5:7b-instruct"


@pytest.fixture
def fake() -> Iterator[FakeOpenAI]:
    with serve_openai() as server:
        yield server


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / ".agent").mkdir(parents=True)
    return root.resolve()


def _global(providers: dict) -> None:
    path = global_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"providers": providers}))


def _launch(workspace: Path, catalog: FakeCatalog | None = None, **kwargs: object) -> Runtime:
    get_settings.cache_clear()
    rt = build_runtime(workspace, set(), terminals=False, catalog=catalog or FakeCatalog([DEFAULT]), plugins_found=[], **kwargs)  # ty: ignore[invalid-argument-type]
    return rt


def _close(rt: Runtime) -> None:
    asyncio.run(rt.close())
    rt.kill_all()


def test_nfr1_the_key_variable_is_stripped_from_children_and_redacted(
    workspace: Path, fake: FakeOpenAI, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: the runtime builds the guard without the providers' secret names, so `bash` sees the key.
    monkeypatch.setenv("MY_LLM", "s3cretvalue123")
    _global({"fake": {"baseURL": fake.url, "apiKeyEnv": "MY_LLM"}})
    rt = _launch(workspace)
    try:
        assert "MY_LLM" not in rt.guard.env.filter(os.environ)
        assert rt.guard.redactor.redact("s3cretvalue123")[0] == "[redacted:env:MY_LLM]"
    finally:
        _close(rt)
