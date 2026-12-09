"""Launch wiring of the providers: routing of the launch model, warnings, held providers, no needless requests,
secret names in the guardrails (AC4, AC6, AC16, AC18, NFR1, NFR7)."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from src.config.settings import get_settings
from src.configguard import GlobalMarker, marker_path
from src.permissions.config import global_settings_path
from src.runtime import Runtime, build_runtime
from src.testing.fakes import FakeCatalog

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


@pytest.mark.parametrize(
    ("flag", "model", "warning"),
    [
        ("hf.co/u/m", "hf.co/u/m", None),
        ("nope/x", "nope/x", "no provider 'nope' is configured; asking Ollama for nope/x"),
        ("ollama/qwen3", "qwen3", None),
        ("fake/m1", "fake/m1", None),
    ],
)
def test_ac4_the_launch_model_is_routed(workspace: Path, fake: FakeOpenAI, flag: str, model: str, warning: str | None) -> None:
    # Bug caught: `hf.co/...` warns, a typo'd provider is silent, `ollama/` is not stripped, or `fake/m1` is Ollama's.
    _global({"fake": {"baseURL": fake.url}})
    ollama = FakeCatalog([DEFAULT], lengths={"hf.co/u/m": 1000, "nope/x": 1000, "qwen3": 1000})
    rt = _launch(workspace, ollama, model=flag)
    try:
        assert rt.provider.model == model
        assert [w for w in rt.warnings if "provider" in w] == ([warning] if warning else [])
        assert [s.name for s in rt.providers.specs] == ["fake"]
        if flag == "fake/m1":
            assert ollama.length_calls == []  # the window was asked of the provider
            assert fake.paths() == ["/v1/models"]
    finally:
        _close(rt)


def test_ac4_without_a_providers_key_a_namespaced_ollama_name_does_not_warn(workspace: Path) -> None:
    # Bug caught: `mannix/llama3.1-8b` (an Ollama namespace) warns about a missing provider in a run that has none.
    rt = _launch(workspace, FakeCatalog([DEFAULT], lengths={"mannix/llama3.1-8b": 1000}), model="mannix/llama3.1-8b")
    try:
        assert rt.provider.model == "mannix/llama3.1-8b"
        assert [w for w in rt.warnings if "provider" in w] == []
    finally:
        _close(rt)


def test_an_ollama_prefixed_project_key_passes_the_installed_check(workspace: Path, fake: FakeOpenAI) -> None:
    # Bug caught: `ollama/qwen3` is looked up as written in Ollama's list (`qwen3:latest`), so it is "not installed".
    _global({"fake": {"baseURL": fake.url}})
    (workspace / ".agent" / "settings.json").write_text(json.dumps({"model": "ollama/qwen3"}))
    rt = _launch(workspace, FakeCatalog([DEFAULT, "qwen3:latest"], lengths={"qwen3": 1000}))
    try:
        assert rt.provider.model == "qwen3"
        assert not [w for w in rt.warnings if "not installed" in w]
        assert fake.requests == []
    finally:
        _close(rt)


def test_ac6_a_held_provider_is_not_loaded_and_its_name_falls_back_to_ollama(workspace: Path, fake: FakeOpenAI) -> None:
    # Bug caught: a provider from a global config that changed behind the agent's back runs before it is trusted.
    _global({"fake": {"baseURL": fake.url, "apiKeyEnv": "FAKE_KEY"}})
    GlobalMarker(marker_path()).write(["~/.config/agent/settings.json"])
    rt = _launch(workspace, FakeCatalog([DEFAULT], lengths={"fake/m1": 1000}), model="fake/m1")
    try:
        assert rt.providers.specs == () and [s.name for s in rt.providers.held] == ["fake"]
        assert rt.provider.model == "fake/m1"
        assert "no provider 'fake' is configured; asking Ollama for fake/m1" in rt.warnings
        assert fake.requests == []
    finally:
        _close(rt)


def test_ac16_an_ollama_launch_makes_no_provider_request(workspace: Path, fake: FakeOpenAI) -> None:
    # Bug caught (NFR7): the launch lists every provider (or asks one about the window) though none was named.
    _global({"fake": {"baseURL": fake.url}})
    rt = _launch(workspace)
    try:
        assert rt.provider.model == DEFAULT
        assert fake.requests == []
    finally:
        _close(rt)


def test_ac18_a_project_key_naming_an_unlisted_provider_model_uses_the_default(workspace: Path, fake: FakeOpenAI) -> None:
    # Bug caught: the project key is checked against Ollama's list (or not at all) for a provider model.
    _global({"fake": {"baseURL": fake.url}})
    (workspace / ".agent" / "settings.json").write_text(json.dumps({"model": "fake/zzz"}))
    ollama = FakeCatalog([DEFAULT])
    rt = _launch(workspace, ollama)
    try:
        assert rt.provider.model == DEFAULT
        assert f"Model fake/zzz from .agent/settings.json is not installed; using {DEFAULT}" in rt.warnings
        assert fake.paths() == ["/v1/models"]
    finally:
        _close(rt)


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
