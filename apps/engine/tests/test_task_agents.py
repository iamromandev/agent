"""A custom subagent with write tools: the parent's undo log, gates and protected folders all apply to it."""

from __future__ import annotations

import asyncio
import json
from datetime import date
from pathlib import Path

import pytest
from sdk.provider import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import ToolContext
from src.agents.loader import AgentDef, Agents
from src.approval import Choice, Decision, NonInteractiveApprover
from src.client.openai import OpenAIClient
from src.config.settings import get_settings
from src.events import AgentEvent
from src.hooks.setup import Hooks
from src.loop import Agent
from src.mode import Mode
from src.permissions.config import global_settings_path
from src.permissions.setup import Rules
from src.provider.config import ProviderSpec
from src.provider.openai import OpenAIProvider
from src.provider.router import RoutedProvider
from src.runtime import build_runtime
from src.testing.fakes import FakeCatalog, Gate, MemoryRecorder, RecordingApprover, ScriptedProvider
from src.tools import default_tools, read_only_tools

from tests.fixtures.openai_server import Reply, serve_openai, sse

ONCE = Decision(Choice.ONCE)
ALWAYS = Decision(Choice.ALWAYS)
DENY = Decision(Choice.DENY)
Script = list[list[ProviderEvent | Gate]]


@pytest.fixture(autouse=True)
def _posix_sh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHELL", "/bin/sh")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.py").write_text("print('hi')\n")
    return root.resolve()


@pytest.fixture
def ctx(workspace: Path) -> ToolContext:
    return ToolContext(workspace=workspace, bash_timeout=5.0)


def _call(call_id: str, name: str, /, **args: object) -> list[ProviderEvent | Gate]:
    return [ToolCallEvent(ToolCall(call_id, name, dict(args))), Done(10, 5)]


def _say(text: str) -> list[ProviderEvent | Gate]:
    return [TextDelta(text), Done(1, 1)]


def _def(name: str, tools: tuple[str, ...] | None) -> AgentDef:
    return AgentDef(name, f"{name} agent", "You are the agent.", tools, None, None, "project", Path("/x") / f"{name}.md")


def _delegate(agent: str = "w") -> list[ProviderEvent | Gate]:
    return _call("t1", "task", description="work", prompt="p", agent=agent)


def _make(
    ctx: ToolContext,
    script: Script,
    decisions: list[Decision] | None = None,
    *,
    tools: tuple[str, ...] = ("read", "write", "edit", "bash"),
    mode: Mode = Mode.BUILD,
    rules: Rules | None = None,
    hooks: Hooks | None = None,
) -> tuple[Agent, ScriptedProvider, RecordingApprover]:
    provider = ScriptedProvider(script, context_window=100_000)
    approver = RecordingApprover(decisions)
    agent = Agent(
        provider,
        default_tools(),
        approver,
        ctx,
        25,
        today=lambda: date(2026, 11, 14),
        recorder=MemoryRecorder(),
        task_tools=read_only_tools(None),
        agents=Agents({"w": _def("w", tools)}, ()),
        rules=rules,
        hooks=hooks,
    )
    agent.set_mode(mode)
    return agent, provider, approver


async def _run(agent: Agent, text: str = "go") -> list[AgentEvent]:
    events: list[AgentEvent] = []
    await agent.run_turn(text, events.append)
    return events


def _tool_message(agent: Agent, call_id: str) -> str:
    return next(m.content for m in agent.history if m.role == "tool" and m.tool_call_id == call_id)


# Step 7: the child's write and edit land in the parent's turn


# Step 8: the dialog names the subagent


# Step 10: the pool is the parent's own instances


async def test_ac12_in_plan_mode_the_child_is_not_offered_write_tools_and_a_forced_call_is_refused(
    ctx: ToolContext, workspace: Path
) -> None:
    script = [_delegate(), _call("w1", "write", path="n.txt", content="x"), _say("r"), _say("done")]
    agent, provider, approver = _make(ctx, script, mode=Mode.PLAN)
    await _run(agent)
    assert provider.requests[1][1] == ["read"]
    assert approver.requests == [] and not (workspace / "n.txt").exists()
    child_results = [m for m in provider.requests[2][0] if m.role == "tool"]
    assert child_results and "plan" in child_results[0].content.lower()


# Step 9: `.agent/agents` is guarded


# Live mode: the child reads the parent's mode at every step


# Hard link to a file under .agent/agents


# Hooks on a custom child's calls


# Remaining gaps


async def test_an_always_in_the_parent_covers_the_childs_next_identical_call(ctx: ToolContext) -> None:
    script = [
        _call("b0", "bash", command="ls"),
        _delegate(),
        _call("b1", "bash", command="ls"),
        _say("r"),
        _say("done"),
    ]
    agent, _, approver = _make(ctx, script, [ALWAYS])
    await _run(agent)
    assert len(approver.requests) == 1 and approver.requests[0].subagent == ""


# Step 12: a pinned model for the child (AC16, AC17)


def _sse_call(name: str, arguments: dict[str, object]) -> Reply:
    call = {"index": 0, "id": "c1", "function": {"name": name, "arguments": json.dumps(arguments)}}
    chunk = {"choices": [{"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 5, "completion_tokens": 1}}
    return Reply(body=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())


def test_ac9_a_custom_agent_with_a_provider_model_runs_on_it_and_the_parent_is_unchanged(workspace: Path) -> None:
    # Bug caught: the child runs on the parent's model (the pin is lost), or pinning switches the parent's route.
    models = {"data": [{"id": "m1"}, {"id": "m2"}]}
    with serve_openai(models=models, chat=[_sse_call("task", {"description": "d", "prompt": "p", "agent": "w"}), sse("text"), sse("text")]) as fake:
        path = global_settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"providers": {"fake": {"baseURL": fake.url}}}))
        (workspace / ".agent" / "agents").mkdir(parents=True)
        (workspace / ".agent" / "agents" / "w.md").write_text("---\ndescription: d\nmodel: fake/m2\n---\nbody\n")
        get_settings.cache_clear()
        rt = build_runtime(workspace, set(), terminals=False, model="fake/m1", catalog=FakeCatalog([]), plugins_found=[])
        assert rt.agents.by_name["w"].resolved_model == "fake/m2"

        async def run() -> str:
            agent = rt.agent_factory(NonInteractiveApprover())
            try:
                await agent.run_turn("go", lambda _: None)
                return agent.provider.model
            finally:
                agent.close()
                await rt.close()

        try:
            parent_model = asyncio.run(run())
        finally:
            rt.kill_all()
    assert [body["model"] for body in fake.chats()] == ["m1", "m2", "m1"]
    assert parent_model == "fake/m1"


class _PinnableScripted(ScriptedProvider):
    """The Ollama side of the router: a pin keeps the same script and request log, like a pinned Ollama provider
    keeps the same server."""

    def pinned(self, model: str) -> _PinnableScripted:
        return self


async def test_ac9_a_parent_on_ollama_runs_a_custom_agent_on_a_provider_model(ctx: ToolContext) -> None:
    # Bug caught: pinning a provider model from an Ollama parent leaves the child on Ollama, or moves the parent.
    ollama = _PinnableScripted([_delegate(), _say("done")], model="qwen3", context_window=100_000)
    with serve_openai(chat=[sse("text")]) as fake:
        spec = ProviderSpec("fake", fake.url)
        client = OpenAIClient(spec, {})
        provider = RoutedProvider(ollama, {"fake": OpenAIProvider(client, spec, "", 100_000)}, "qwen3", 100_000)
        defn = AgentDef("w", "w agent", "You are the agent.", None, "fake/m1", "fake/m1", "project", Path("/x/w.md"))
        agent = Agent(
            provider,
            default_tools(),
            RecordingApprover(),
            ctx,
            25,
            today=lambda: date(2026, 11, 14),
            recorder=MemoryRecorder(),
            task_tools=read_only_tools(None),
            agents=Agents({"w": defn}, ()),
        )
        try:
            await _run(agent)
        finally:
            await client.aclose()
    assert [body["model"] for body in fake.chats()] == ["m1"]
    assert [model for model, _ in ollama.used] == ["qwen3", "qwen3"]
    assert agent.provider.model == "qwen3"


# `read` of an image in a child: the vision answer is by the child's own model (AC8, AC11)
