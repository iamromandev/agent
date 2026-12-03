from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from core.engine.events import AgentEvent, WorkflowLine, WorkflowProgress
from core.engine.loop import Agent
from core.engine.permissions.setup import Rules
from core.engine.tools.base import Tool, ToolContext
from core.engine.workflows.loader import parse_workflow
from core.engine.workflows.manifest import load
from core.engine.workflows.model import PlanSummary, RunResult, Workflow
from core.engine.workflows.runner import WorkflowRunner
from core.engine.workflows.runs import RunIndex
from core.engine.workflows.timings import TimingStore
from core.testing.fakes import MemoryRecorder, RecordingApprover, ScriptedProvider
from core.testing.workflow_data import answer, reel_data, scenes, workflow
from core.testing.workflow_fakes import AssembleVideo, GenerateImage, Speak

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
        return [(e.level, e.text) for e in self.items if isinstance(e, WorkflowLine)]

    @property
    def progress(self) -> list[str]:
        return [e.text for e in self.items if isinstance(e, WorkflowProgress)]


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
    approved: list[PlanSummary] = field(default_factory=list)
    answer_yes: bool = True

    async def approve(self, plan: PlanSummary) -> bool:
        self.approved.append(plan)
        return self.answer_yes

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
    runner = WorkflowRunner(agent, lambda: tools, ctx, the_rules, index, now=lambda: NOW, timings=timings)
    return Env(workspace, agent, provider, approver, recorder, runner, index, img, voice, video)


async def run(env: Env, wf: Workflow | None = None, text: str = "cats", sink: Sink | None = None) -> RunResult:
    return await env.runner.run(wf or workflow(), text, sink or Sink(), env.approve)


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

    result = await env.runner.resume(lookup(wf), None, Sink(), env.approve)

    assert not result.ok
    assert env.voice.calls == []






# --- AC10: undo -------------------------------------------------------------------------------










# --- review fixes -----------------------------------------------------------------------------


def two_model_steps() -> dict[str, Any]:
    data = reel_data()
    data["steps"].insert(
        1, {"id": "titles", "kind": "model", "prompt": "{story.scenes}", "schema": {"type": "object"}}
    )
    return data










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

    a = await env.runner.run(first, "cats", Sink(), env.approve)
    b = await env.runner.run(second, "cats", Sink(), env.approve)
    env.voice.fail_on = set()

    assert a.run == b.run == RUN and a.folder != b.folder
    both = {"reel": first, "other": second}
    resumed_b = await env.runner.resume(both.get, None, Sink(), env.approve)  # type: ignore[arg-type]
    resumed_a = await env.runner.resume(both.get, None, Sink(), env.approve)  # type: ignore[arg-type]
    assert resumed_b.ok and resumed_b.folder == b.folder
    assert resumed_a.ok and resumed_a.folder == a.folder
























