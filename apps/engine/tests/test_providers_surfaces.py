"""Provider models on the non-chat surfaces: `agent run` and workflow model steps (R24, AC11)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from sdk.provider import Message, ProviderError
from src.commands.builtins import BUILTINS
from src.config.settings import get_settings
from src.events import AgentEvent, AssistantText, Notice, TurnEnded
from src.headless import HeadlessCallbacks, HeadlessOptions, run_headless
from src.operations import AgentOperation
from src.permissions.config import global_settings_path
from src.runtime import build_runtime
from src.testing.fakes import FakeCatalog, RecordingApprover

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


def test_a_workflow_model_step_runs_on_the_provider_and_records_the_full_name(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: `Operation.ask` is bound to the Ollama side, or its usage record names the wire id `m1`.
    with serve_openai(chat=[sse("text")]) as fake:
        _configure(fake, monkeypatch)
        rt = build_runtime(workspace, BUILTINS, terminals=False, model="fake/m1", catalog=FakeCatalog([]), plugins_found=[])

        async def run() -> tuple[str | ProviderError, list[str], list[int]]:
            agent = rt.agent_factory(RecordingApprover())
            try:
                reply = await AgentOperation(agent, lambda _: None, "plug").ask([Message("user", "q")])
                return reply, [name for name, _ in agent.usage.by_model], [u.workflow_calls for _, u in agent.usage.by_model]
            finally:
                agent.close()
                await rt.close()

        try:
            reply, models, workflow_calls = asyncio.run(run())
        finally:
            rt.kill_all()

    assert reply == "Hello world"
    assert fake.chats()[0]["model"] == "m1"
    assert models == ["fake/m1"]
    assert workflow_calls == [1]  # the usage record carries `workflow: true`


@pytest.mark.parametrize("vision", [True, False])
def test_an_image_mention_reaches_a_provider_as_a_content_part_only_with_vision(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, vision: bool
) -> None:
    # Bug caught: RoutedCatalog.capabilities is not wired into VisionCheck, so images are dropped on a vision model
    # or sent to one without vision.
    (workspace / "a.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 64)
    events: list[AgentEvent] = []
    with serve_openai(chat=[sse("text")]) as fake:
        _configure(fake, monkeypatch, models={"m1": {"vision": vision}})
        code = run_headless(
            HeadlessOptions(workspace=workspace, prompt="see @a.png", model="fake/m1", no_save=True),
            HeadlessCallbacks(on_event=events.append),
            plugins_found=[],
        )
    assert code == 0
    content = fake.chats()[0]["messages"][-1]["content"]
    warnings = [e.text for e in events if isinstance(e, Notice)]
    if vision:
        assert isinstance(content, list)
        assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    else:
        assert isinstance(content, str)
        assert "not attached a.png (model 'fake/m1' has no vision)" in warnings
