from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from sdk.tools.base import Tool, ToolContext, Work
from src.events import AgentEvent, OperationLine, OperationStatus
from src.loop import Agent
from src.operations import AgentOperation
from src.permissions.setup import Rules
from src.testing.fakes import MemoryRecorder, RecordingApprover, ScriptedProvider
from src.testing.workflow_data import answer, reel_data, scenes, workflow
from src.testing.workflow_fakes import AssembleVideo, GenerateImage, Speak, WriteFileTool
from src.workflows.loader import parse_workflow
from src.workflows.manifest import load
from src.workflows.model import RunResult, Workflow
from src.workflows.runner import WorkflowRunner
from src.workflows.runs import RunIndex
from src.workflows.timings import TimingStore

NOW = datetime(2026, 11, 20, 10, 30, tzinfo=UTC)
RUN = "20261120-1030-cats"
FOLDER = f"workflows/reel/{RUN}"

class Sink:
    def __init__(self) -> None:
        self.items: list[AgentEvent] = []

    def __call__(self, event: AgentEvent) -> None:
        self.items.append(event)

    @property
    def lines(self) -> list[tuple[str, str]]:
        return [(e.level, e.text) for e in self.items if isinstance(e, OperationLine)]

    @property
    def progress(self) -> list[str]:
        return [e.text for e in self.items if isinstance(e, OperationStatus)]


Plan = tuple[str, str, tuple[str, ...]]  # (title, text, ids) of one plan dialog


class RunOp(AgentOperation):
    """The real operation over the test's agent, with the tools the test offers and a plan dialog that records what it
    was shown and answers `env.answer_yes` (the approver's own dialog is not under test here)."""

    def __init__(self, env: Env, sink: Sink) -> None:
        super().__init__(env.agent, sink, "workflow")
        self.env = env

    def tools(self) -> list[Tool]:
        return self.env.tools

    async def approve(self, title: str, text: str, ids: Collection[str]) -> bool:
        self.env.approved.append((title, text, tuple(ids)))
        if self.env.answer_yes:
            self._approved.update(ids)  # what a real Allow does
        return self.env.answer_yes


@dataclass
class Env:
    workspace: Path
    agent: Agent
    provider: ScriptedProvider
    approver: RecordingApprover
    recorder: MemoryRecorder
    runner: WorkflowRunner
    index: RunIndex
    img: GenerateImage
    voice: Speak
    video: AssembleVideo
    tools: list[Tool]
    approved: list[Plan] = field(default_factory=list)
    answer_yes: bool = True

    def op(self, sink: Sink | None = None) -> RunOp:
        return RunOp(self, sink or Sink())

    @property
    def run_folder(self) -> Path:
        return self.workspace / FOLDER


def build(
    tmp_path: Path,
    script: list[list[Any]],
    *,
    rules: Rules | None = None,
    extra: list[Tool] | None = None,
    skip: tuple[type[Tool], ...] = (),
    timings: TimingStore | None = None,
) -> Env:
    workspace = (tmp_path / "ws").resolve()
    workspace.mkdir(exist_ok=True)
    ctx = ToolContext(workspace=workspace, bash_timeout=5.0)
    provider = ScriptedProvider(script, context_window=10_000)
    approver = RecordingApprover()
    recorder = MemoryRecorder()
    the_rules = rules or Rules.empty()
    agent = Agent(provider, [], approver, ctx, 25, today=lambda: date(2026, 11, 20), recorder=recorder, rules=the_rules)
    img, voice, video = GenerateImage(), Speak(), AssembleVideo()
    tools: list[Tool] = [t for t in (img, voice, video) if not isinstance(t, skip)] + (extra or [])
    index = RunIndex(tmp_path / "data" / "runs.json")
    runner = WorkflowRunner(index, now=lambda: NOW, timings=timings)
    return Env(workspace, agent, provider, approver, recorder, runner, index, img, voice, video, tools)


async def run(env: Env, wf: Workflow | None = None, text: str = "cats", sink: Sink | None = None) -> RunResult:
    return await env.runner.run(wf or workflow(), text, env.op(sink))


def indexed_state(env: Env) -> str:
    entry = env.index.find(RUN)
    assert entry is not None
    return entry.state


def lookup(wf: Workflow):
    return lambda name: wf if name == wf.name else None


# --- AC5: the model step ----------------------------------------------------------------------


# --- AC3 / AC6: the plan ----------------------------------------------------------------------


# --- AC7: running -----------------------------------------------------------------------------


async def test_calls_run_in_order_without_asking(tmp_path: Path) -> None:
    env = build(tmp_path, [answer(scenes(2))])
    order: list[str] = []
    for tool in (env.img, env.voice, env.video):
        tool.log = order

    sink = Sink()
    result = await run(env, sink=sink)

    assert result.ok, result.line
    assert order == [
        "generate_image:s1.png",
        "generate_image:s2.png",
        "speak:v1.wav",
        "speak:v2.wav",
        "assemble_video:reel.mp4",
    ]
    assert env.approver.requests == []
    assert result.line == f"workflow reel finished: 5 calls, files in {FOLDER}"
    assert sink.lines[0] == ("info", f"✓ generate_image {FOLDER}/s1.png (1 file)")
    assert len(sink.lines) == 5
    manifest = load(env.run_folder)
    assert manifest is not None
    assert [c["state"] for c in manifest["calls"]] == ["done"] * 5
    assert indexed_state(env) == "done"


# --- AC8: resume ------------------------------------------------------------------------------


async def failed_run(tmp_path: Path, scene_count: int = 2) -> tuple[Env, Workflow]:
    env = build(tmp_path, [answer(scenes(scene_count))])
    env.voice.fail_on = {f"{FOLDER}/v2.wav"}
    wf = workflow()
    await run(env, wf)
    env.voice.fail_on = set()
    for tool in (env.img, env.voice, env.video):
        tool.calls.clear()
    return env, wf


async def test_resume_declined_runs_nothing(tmp_path: Path) -> None:
    env, wf = await failed_run(tmp_path)
    env.answer_yes = False

    result = await env.runner.resume(lookup(wf), None, env.op())

    assert not result.ok
    assert env.voice.calls == []


# --- AC10: undo -------------------------------------------------------------------------------


# --- review fixes -----------------------------------------------------------------------------


async def test_a_nan_answer_is_not_taken(tmp_path: Path) -> None:
    bad = '{"scenes": [{"image_prompt": "p", "narration": NaN}]}'
    env = build(tmp_path, [answer(bad), answer(bad)])

    result = await run(env)

    assert not result.ok
    assert "the answer is not JSON" in result.line


def named(name: str) -> Workflow:
    return parse_workflow(name, "project", Path(f"/w/{name}.json"), json.dumps(reel_data()).encode())


async def test_two_workflows_in_the_same_minute_keep_separate_resumable_runs(tmp_path: Path) -> None:
    env = build(tmp_path, [answer(scenes(2)), answer(scenes(2))])
    env.voice.fail_on = {f"workflows/reel/{RUN}/v2.wav", f"workflows/other/{RUN}/v2.wav"}
    first, second = named("reel"), named("other")

    a = await env.runner.run(first, "cats", env.op())
    b = await env.runner.run(second, "cats", env.op())
    env.voice.fail_on = set()

    assert a.run == b.run == RUN and a.folder != b.folder
    both = {"reel": first, "other": second}
    resumed_b = await env.runner.resume(both.get, None, env.op())  # type: ignore[arg-type]
    resumed_a = await env.runner.resume(both.get, None, env.op())  # type: ignore[arg-type]
    assert resumed_b.ok and resumed_b.folder == b.folder
    assert resumed_a.ok and resumed_a.folder == a.folder


# --- timings: a finished call is recorded by the amount its tool measured --------------------


class MeasuredSpeak(WriteFileTool):
    """A `speak` whose amount after the call (`done`) is far larger than its plan-time one."""

    name = "speak"

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[tuple[bool, ToolContext]] = []

    def work(self, args: dict[str, Any], ctx: ToolContext, done: bool = False) -> Work | None:
        self.asked.append((done, ctx))
        return Work(1e9 if done else 1.0, 4.0)


async def test_a_finished_call_is_timed_by_the_amount_its_tool_measured(tmp_path: Path) -> None:
    speak, timings = MeasuredSpeak(), TimingStore(None)
    env = build(tmp_path, [answer(scenes(1))], skip=(Speak,), extra=[speak], timings=timings)
    assert (await run(env)).ok
    done = [ctx for was_done, ctx in speak.asked if was_done]
    assert len(done) == 1 and done[0].workspace == env.workspace  # asked once, with the run's own context
    seconds = round(1024 * 1024 * 9 * 4.24e-5 + 4.0 + 6.5)  # the plan used 1.0
    assert f"about {max(1, round(seconds / 60))} min (" in env.approved[0][1]
    (rate,) = timings.values("speak")
    assert 0 < rate < 1e-6  # seconds / 1e9: the measured amount, not the plan's
