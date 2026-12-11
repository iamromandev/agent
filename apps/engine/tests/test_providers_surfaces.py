"""Provider models on a non-chat surface: `agent run` needs no Ollama (R24, AC11)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine.config.settings import get_settings
from engine.events import AgentEvent, AssistantText, Notice, TurnEnded
from engine.headless import HeadlessCallbacks, HeadlessOptions, run_headless
from engine.permissions.config import global_settings_path
from tests.fixtures.openai_server import FakeOpenAI, refused_url, serve_openai, sse

KEY = "sk-surfaces-9876543210"


def _configure(
    fake: FakeOpenAI, monkeypatch: pytest.MonkeyPatch, ollama: str | None = None, models: dict | None = None
) -> None:
    path = global_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    entry: dict = {"baseURL": fake.url, "apiKeyEnv": "FAKE_KEY"}
    if models is not None:
        entry["models"] = models
    path.write_text(json.dumps({"providers": {"fake": entry}}))
    monkeypatch.setenv("FAKE_KEY", KEY)
    if ollama is not None:
        monkeypatch.setenv("AGENT_OLLAMA_URL", ollama)
    get_settings.cache_clear()


def test_agent_run_on_a_provider_model_needs_no_ollama(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: the headless launch (model lookup, `check`) still asks Ollama, so a user with only a provider
    # gets "cannot reach Ollama" and no turn.
    events: list[AgentEvent] = []
    with refused_url() as nothing, serve_openai(chat=[sse("text")]) as fake:
        _configure(fake, monkeypatch, ollama=nothing.removesuffix("/v1"))
        code = run_headless(
            HeadlessOptions(workspace=workspace, prompt="hi", model="fake/m1", no_save=True),
            HeadlessCallbacks(on_event=events.append),
            plugins_found=[],
        )

    assert code == 0
    assert "".join(e.delta for e in events if isinstance(e, AssistantText)) == "Hello world"
    assert not [e for e in events if isinstance(e, Notice) and e.level == "error"]
    assert [e.status for e in events if isinstance(e, TurnEnded)] == ["done"]
    assert fake.chats()[0]["model"] == "m1"
