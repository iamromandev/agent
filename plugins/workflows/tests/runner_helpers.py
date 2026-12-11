"""Shared setup of the runner tests: an `Env` of fake tools, a fake operation and a runner."""


from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sdk.tools.base import Tool, ToolContext

from workflows_plugin.recipes.model import RunResult, Workflow
from workflows_plugin.runs.index import RunIndex
from workflows_plugin.runs.runner import WorkflowRunner
from workflows_plugin.runs.timings import TimingStore
from workflows_plugin.testing import (
    AssembleVideo,
    FakeOperation,
    GenerateImage,
    Speak,
    workflow,
)

NOW = datetime(2026, 11, 20, 10, 30, tzinfo=UTC)
RUN = "20261120-1030-cats"
FOLDER = f"workflows/reel/{RUN}"


@dataclass
class Env:
    workspace: Path
    ctx: ToolContext
    script: list[list[Any]]
    runner: WorkflowRunner
    index: RunIndex
    img: GenerateImage
    voice: Speak
    video: AssembleVideo
    tools: list[Tool]
    ops: list[FakeOperation] = field(default_factory=list)
    answer_yes: bool = True

    def op(self) -> FakeOperation:
        op = FakeOperation(self.ctx, self.tools, self.script, answer_yes=lambda: self.answer_yes)
        self.ops.append(op)
        return op

    @property
    def requests(self) -> list[list[Any]]:
        """Every model request of every operation, in order."""
        return [r for op in self.ops for r in op.requests]

    @property
    def approved(self) -> list[tuple[str, str, tuple[str, ...]]]:
        return [p for op in self.ops for p in op.plans]

    @property
    def run_folder(self) -> Path:
        return self.workspace / FOLDER


def build(
    tmp_path: Path,
    script: list[list[Any]],
    *,
    extra: list[Tool] | None = None,
    skip: tuple[type[Tool], ...] = (),
    timings: TimingStore | None = None,
) -> Env:
    workspace = (tmp_path / "ws").resolve()
    workspace.mkdir(exist_ok=True)
    ctx = ToolContext(workspace=workspace, bash_timeout=5.0)
    img, voice, video = GenerateImage(), Speak(), AssembleVideo()
    tools: list[Tool] = [t for t in (img, voice, video) if not isinstance(t, skip)] + (extra or [])
    index = RunIndex(tmp_path / "data" / "runs.json")
    runner = WorkflowRunner(index, now=lambda: NOW, timings=timings)
    return Env(workspace, ctx, script, runner, index, img, voice, video, tools)


async def run(env: Env, wf: Workflow | None = None, text: str = "cats") -> RunResult:
    return await env.runner.run(wf or workflow(), text, env.op())


def indexed_state(env: Env) -> str:
    entry = env.index.find(RUN)
    assert entry is not None
    return entry.state


def lookup(wf: Workflow):
    return lambda name: wf if name == wf.name else None
