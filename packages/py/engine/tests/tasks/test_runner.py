"""The `tasks` tool: parallel write-capable children in private copies of the workspace."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import os
import shutil
import subprocess
from collections.abc import AsyncGenerator, Sequence
from datetime import date
from pathlib import Path

import pytest
from sdk.guardrails.setup import Guardrails
from sdk.provider import (
    Done,
    Message,
    ProviderError,
    ProviderEvent,
    TextDelta,
    ToolCall,
    ToolCallEvent,
    ToolSpec,
)
from sdk.tools.base import ToolContext

from engine.agents.loader import AgentDef, Agents
from engine.approval import ApprovalRequest, Approver, Choice, Decision
from engine.checkpoints.git import find_git
from engine.checkpoints.store import CheckpointStore
from engine.hooks.setup import Hooks
from engine.instruction_settings import InstructionSources
from engine.loop import Agent
from engine.provider.windows import Windows
from engine.tasks.runner import TasksTool
from engine.tasks.worktree import WorktreeStore
from engine.testing.fakes import ChoosingApprover, MemoryRecorder, ScriptedProvider
from engine.tools import default_tools

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


class JobProvider(ScriptedProvider):
    """Answers by what the prompt says. Parent ("go"): call `tasks` with `self.jobs`, then say done. Child: `write:N:tag`
    writes N files in one reply, `bash:<command>` asks for a command, `big` replies with 50,000 characters, anything
    else just reports, `fail` is a provider error and `loop` calls `read` forever. Every child's first request waits
    until `gate_at` children are in it (no wall clock), then lingers 50 ms, so the peak of running children is measured."""

    def __init__(self, jobs: list[dict[str, str]], gate_at: int = 0) -> None:
        super().__init__([], context_window=100_000)
        self.jobs = jobs
        self.active = 0
        self.peak = 0
        self.gate_at = gate_at
        self.reached = asyncio.Event()
        self.child_tools: list[tuple[str, ...]] = []  # the tool names each child request offered
        self.results: list[str] = []  # the tool results the children saw
        self.pins: list[tuple[str, int | None]] = []  # the model and window of each pinned child

    def pinned(self, model: str, window: int | None = None) -> JobProvider:
        self.pins.append((model, window))
        return self

    async def stream(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AsyncGenerator[ProviderEvent]:
        user = next(m.content for m in messages if m.role == "user")
        answered = messages[-1].role == "tool"
        if user != "go":
            self.child_tools.append(tuple(sorted(t.name for t in tools)))
            if answered:
                self.results.append(messages[-1].content)
        if user == "go":
            if answered:
                yield TextDelta("all done")
            else:
                yield ToolCallEvent(ToolCall("t1", "tasks", {"jobs": self.jobs}))
            yield Done(5, 5)
            return
        kind, _, rest = user.partition(":")
        if kind == "loop":
            yield ToolCallEvent(ToolCall("l", "read", {"path": "a.txt"}))
            yield Done(5, 5)
            return
        if answered:
            yield TextDelta(f"report for {user}")
            yield Done(5, 5)
            return
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            if self.gate_at and self.active >= self.gate_at:
                self.reached.set()
            if self.gate_at:
                await asyncio.wait_for(self.reached.wait(), 10)
            await asyncio.sleep(0.05)
        finally:
            self.active -= 1
        if kind == "fail":
            yield ProviderError("boom")
            return
        if kind == "write":
            count, _, tag = rest.partition(":")
            for i in range(int(count)):
                yield ToolCallEvent(ToolCall(f"w{i}", "write", {"path": f"{tag}/f{i}.txt", "content": f"{tag} {i}\n"}))
        elif kind == "bash":
            yield ToolCallEvent(ToolCall("b1", "bash", {"command": rest}))
        elif kind == "big":
            yield TextDelta("x" * 50_000)
        else:
            yield TextDelta(f"report for {user}")
        yield Done(5, 5)


class SlowApprover:
    """Allows everything; records the labels in arrival order and how many asks were open at once."""

    def __init__(self) -> None:
        self.requests: list[ApprovalRequest] = []
        self.open = 0
        self.peak = 0

    async def ask(self, request: ApprovalRequest) -> Decision:
        self.requests.append(request)
        self.open += 1
        self.peak = max(self.peak, self.open)
        await asyncio.sleep(0.02)
        self.open -= 1
        return Decision(Choice.ONCE)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True, env={"PATH": os.environ["PATH"]})


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    root = root.resolve()
    _git(root, "init", "-q")
    (root / "a.txt").write_text("a\n")
    return root


def _world(
    tmp_path: Path,
    repo: Path,
    jobs: list[dict[str, str]],
    approver: Approver | None = None,
    max_parallel: int = 4,
    agents: Agents | None = None,
    hooks: Hooks | None = None,
    gate_at: int = 0,
    max_steps: int = 15,
    checkpoints: CheckpointStore | None = None,
    instruction_sources: InstructionSources | None = None,
) -> tuple[Agent, JobProvider, WorktreeStore, TasksTool]:
    env = dict(os.environ)
    git = find_git(env, repo)
    assert git is not None
    store = WorktreeStore(repo, tmp_path / "data" / "agent" / "tasks", Guardrails.off(repo), env, git)
    provider = JobProvider(jobs, gate_at)
    agent = Agent(
        provider,
        default_tools(),
        approver or SlowApprover(),
        ToolContext(workspace=repo, bash_timeout=10.0),
        25,
        today=lambda: date(2026, 11, 14),
        recorder=MemoryRecorder(),
        task_max_steps=max_steps,
        tasks=store,
        tasks_max_parallel=max_parallel,
        agents=agents,
        hooks=hooks if hooks is not None else Hooks.empty(),
        checkpoints=checkpoints,
        instruction_sources=instruction_sources,
    )
    tool = next(t for t in agent.tools if isinstance(t, TasksTool))
    return agent, provider, store, tool


def _job(prompt: str, description: str = "a job") -> dict[str, str]:
    return {"description": description, "prompt": prompt}


def _applied_world(
    tmp_path: Path, repo: Path, jobs: list[dict[str, str]], chooser: ChoosingApprover, checkpoints: bool = False
) -> tuple[Agent, WorktreeStore]:
    shadow = None
    if checkpoints:
        shadow = CheckpointStore(repo, tmp_path / "data" / "checkpoints", Guardrails.off(repo), dict(os.environ))
    agent, _, store, _ = _world(tmp_path, repo, jobs, chooser, checkpoints=shadow)
    return agent, store


async def test_a_job_agent_gets_the_parents_instruction_sources_and_its_own_worktree(
    tmp_path: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import engine.loop

    sources = InstructionSources(global_settings=tmp_path / "g.json", project_settings=tmp_path / "p.json")
    children: list[Agent] = []

    class Spy(Agent):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            children.append(self)

    monkeypatch.setattr(engine.loop, "Agent", Spy)
    own = AgentDef("w", "d", "You work.", None, None, "small", "project", Path("/x/w.md"))
    jobs = [{**_job("look"), "agent": "w"}]
    agent, provider, _, _ = _world(tmp_path, repo, jobs, ChoosingApprover(), agents=Agents({"w": own}, ()), instruction_sources=sources)
    agent.windows = Windows(8192, False, lambda name: name == "fake")
    await agent.run_turn("go", lambda e: None)
    assert provider.pins == [("small", 8192)]  # not the hosted parent's window (R18)
    assert [c.instruction_sources for c in children] == [sources]
    assert children[0].ctx.workspace != repo


async def test_no_question_is_asked_when_no_job_changed_a_file(tmp_path: Path, repo: Path) -> None:
    chooser = ChoosingApprover()
    agent, _ = _applied_world(tmp_path, repo, [_job("look", "just reading")], chooser)

    await agent.run_turn("go", lambda e: None)

    output = next(m.content for m in agent.history if m.role == "tool")
    assert chooser.apply_requests == [] and "applied" not in output


class PricedJobs(JobProvider):
    """Every reply has a cost, and a pinned child runs under its own model name."""

    def pinned(self, model: str, window: int | None = None) -> PricedJobs:
        child = copy.copy(self)
        child.model = model
        return child

    async def stream(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AsyncGenerator[ProviderEvent]:
        async for event in super().stream(messages, tools):
            yield dataclasses.replace(event, cost=0.5 if self.model == "small" else 0.25) if isinstance(event, Done) else event


async def test_parallel_jobs_are_recorded_in_the_parents_session(tmp_path: Path, repo: Path) -> None:
    # Bug caught: the calls of parallel jobs are missing from the session's tokens and money, or one job's replaces
    # another's.
    own = AgentDef("w", "d", "You work.", None, None, "small", "project", Path("/x/w.md"))
    jobs = [{**_job("one"), "agent": "w"}, {**_job("two"), "agent": "w"}, {**_job("fail"), "agent": "w"}]
    agent, _, _, _ = _world(tmp_path, repo, jobs, ChoosingApprover(), agents=Agents({"w": own}, ()))
    agent.provider = PricedJobs(jobs)
    agent.provider.reports_cost = True

    await agent.run_turn("go", lambda event: None)

    used = {name: (u.calls, u.input_tokens, u.cost, u.unpriced) for name, u in agent.usage.by_model}
    assert used == {"fake": (2, 10, 0.5, 0), "small": (2, 10, 1.0, 0)}  # the refused job isn't a call
