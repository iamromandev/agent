"""Launch-time resolution of the `model:` keys of custom agents (AC15, NFR3)."""

from __future__ import annotations

import asyncio
import builtins
import json
from pathlib import Path

import pytest
from sdk.models import ModelInfo
from sdk.provider import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent

from engine.config.settings import get_settings
from engine.mode import Mode
from engine.permissions.config import global_settings_path
from engine.runtime import build_runtime
from engine.testing.fakes import FakeCatalog, Gate, RecordingApprover, ScriptedProvider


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
        rt = build_runtime(ws, set(), terminals=False, catalog=CountingCatalog(["x"]))
        asyncio.run(rt.close())
    assert rt.agents.by_name["good"].resolved_model == "fake/m1"
    assert rt.agents.by_name["bad"].resolved_model is None
    assert any("fake/zzz" in w and "not installed" in w for w in rt.agents.warnings)


async def test_ask_user_is_offered_to_the_main_agent_in_every_mode_and_to_no_child(ws: Path) -> None:
    # Bug caught: plan mode hides the tool, or a subagent (read-only or custom) gets it and asks from inside a task.
    (ws / ".agent" / "agents" / "w.md").write_text("---\ndescription: d\ntools: read, ask_user\n---\nbody\n")

    def delegate(call_id: str, **args: str) -> list[ProviderEvent | Gate]:
        return [ToolCallEvent(ToolCall(call_id, "task", {"description": "d", "prompt": "p", **args})), Done(1, 1)]

    reply: list[ProviderEvent | Gate] = [TextDelta("ok"), Done(1, 1)]
    provider = ScriptedProvider([delegate("t1"), reply, delegate("t2", agent="w"), reply, reply], context_window=100_000)
    rt = build_runtime(ws, set(), terminals=False, provider=provider, ask_user=True)
    try:
        agent = rt.agent_factory(RecordingApprover([]))
        assert rt.questions is not None
        for mode in Mode:
            assert "ask_user" in [t.name for t in agent.tools_for(mode)], mode
        await agent.run_turn("go", lambda _: None)
    finally:
        await rt.close()
    main, child, main_again, custom, _ = [tools for _, tools in provider.requests]
    assert "ask_user" in main and "ask_user" in main_again
    assert "read" in child and "ask_user" not in child
    assert custom == ["read"]


async def test_ask_user_is_absent_unless_asked_for_and_a_deny_rule_for_it_is_still_a_known_one(ws: Path) -> None:
    # Bug caught: `agent run` or the daemon offers a question nobody can answer; a deny rule warns "never applies".
    path = global_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"permissions": {"deny": ["ask_user"]}}))
    get_settings.cache_clear()
    rt = build_runtime(ws, set(), terminals=False, provider=ScriptedProvider([]))
    try:
        agent = rt.agent_factory(RecordingApprover([]))
        assert "ask_user" not in [t.name for t in agent.all_tools()] and rt.questions is None
        assert not [w for w in rt.warnings if "ask_user" in w]
    finally:
        await rt.close()
