"""The `tasks` tool: parallel write-capable children in private copies of the workspace."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import AsyncGenerator, Callable, Sequence
from datetime import date
from pathlib import Path

import pytest
from core.engine.agents.loader import Agents
from core.engine.approval import ApprovalRequest, Approver, Choice, Decision
from core.engine.checkpoints.git import find_git
from core.engine.checkpoints.store import CheckpointStore
from core.engine.events import AgentEvent
from core.engine.guardrails.setup import Guardrails
from core.engine.hooks.setup import Hooks
from core.engine.loop import Agent
from core.engine.provider.base import (
    Done,
    Message,
    ProviderError,
    ProviderEvent,
    TextDelta,
    ToolCall,
    ToolCallEvent,
    ToolSpec,
)
from core.engine.tasks.runner import TasksTool
from core.engine.tasks.worktree import Worktree, WorktreeStore
from core.engine.tools import default_tools
from core.engine.tools.base import Prepared, ToolContext, ToolResult
from core.engine.tools.text import TOOL_OUTPUT_LIMIT
from core.engine.turn_diff import DiffItem
from core.testing.fakes import ChoosingApprover, MemoryRecorder, ScriptedProvider
from core.testing.helpers import wait_until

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


def _tree_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts):
        digest.update(str(path.relative_to(root)).encode() + path.read_bytes())
    return digest.hexdigest()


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
    )
    tool = next(t for t in agent.tools if isinstance(t, TasksTool))
    return agent, provider, store, tool


def _job(prompt: str, description: str = "a job") -> dict[str, str]:
    return {"description": description, "prompt": prompt}


@pytest.mark.parametrize(
    "jobs",
    [[]],
)
async def test_bad_jobs_are_invalid_arguments(tmp_path: Path, repo: Path, jobs: object) -> None:
    _, _, _, tool = _world(tmp_path, repo, [])

    result = await tool.prepare({"jobs": jobs}, ToolContext(workspace=repo, bash_timeout=1.0))

    assert getattr(result, "summary", None) == "invalid arguments"















def _status(wt: Worktree) -> str:
    return json.loads((wt.folder.parent / "meta.json").read_text())["status"]


async def _execute(tool: TasksTool, jobs: list[dict[str, str]], repo: Path) -> ToolResult:
    prepared = await tool.prepare({"jobs": jobs}, ToolContext(workspace=repo, bash_timeout=1.0))
    assert isinstance(prepared, Prepared)
    return await prepared.execute()


async def _cancelled(agent: Agent, until: Callable[[], bool]) -> list[AgentEvent]:
    events: list[AgentEvent] = []
    turn = asyncio.create_task(agent.run_turn("go", events.append))
    await wait_until(until)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    return events




















async def test_eight_jobs_with_reports_fit_the_limit(tmp_path: Path, repo: Path) -> None:
    jobs = [_job("big", f"b{n}") for n in range(8)]
    _, _, _, tool = _world(tmp_path, repo, jobs)
    result = await _execute(tool, jobs, repo)

    assert len(result.output) <= TOOL_OUTPUT_LIMIT
    assert all(f"[job {n} " in result.output for n in range(1, 9))












def _items(count: int, path: str = "f{n}.txt") -> tuple[DiffItem, ...]:
    return tuple(DiffItem(path.format(n=n), "A", 1, 0) for n in range(count))






def _ids(*numbers: int):  # a chooser: the copy ids of these job numbers
    return lambda request: tuple(j.id for j in request.jobs if j.number in numbers)


def _applied_world(
    tmp_path: Path, repo: Path, jobs: list[dict[str, str]], chooser: ChoosingApprover, checkpoints: bool = False
) -> tuple[Agent, WorktreeStore]:
    shadow = None
    if checkpoints:
        shadow = CheckpointStore(repo, tmp_path / "data" / "checkpoints", Guardrails.off(repo), dict(os.environ))
    agent, _, store, _ = _world(tmp_path, repo, jobs, chooser, checkpoints=shadow)
    return agent, store












async def test_no_question_is_asked_when_no_job_changed_a_file(tmp_path: Path, repo: Path) -> None:
    chooser = ChoosingApprover()
    agent, _ = _applied_world(tmp_path, repo, [_job("look", "just reading")], chooser)

    await agent.run_turn("go", lambda e: None)

    output = next(m.content for m in agent.history if m.role == "tool")
    assert chooser.apply_requests == [] and "applied" not in output
















