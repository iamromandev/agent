from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from runner_helpers import FOLDER, RUN, Env, build, indexed_state, lookup, run
from sdk.tools.base import ToolContext, Work

from workflows_plugin.recipes.loader import parse_workflow
from workflows_plugin.recipes.model import Workflow
from workflows_plugin.runs.manifest import load
from workflows_plugin.runs.timings import TimingStore
from workflows_plugin.testing import Speak, WriteFileTool, answer, reel_data, scenes, workflow

# --- AC5: the model step ----------------------------------------------------------------------


# --- AC3 / AC6: the plan ----------------------------------------------------------------------


# --- AC7: running -----------------------------------------------------------------------------


async def test_calls_run_in_order_without_asking(tmp_path: Path) -> None:
    env = build(tmp_path, [answer(scenes(2))])
    order: list[str] = []
    for tool in (env.img, env.voice, env.video):
        tool.log = order

    result = await run(env)
    lines = env.ops[0].lines

    assert result.ok, result.line
    assert order == [
        "generate_image:s1.png",
        "generate_image:s2.png",
        "speak:v1.wav",
        "speak:v2.wav",
        "assemble_video:reel.mp4",
    ]
    assert result.line == f"workflow reel finished: 5 calls, files in {FOLDER}"
    assert lines[0] == ("info", f"✓ generate_image {FOLDER}/s1.png (1 file)")
    assert len(lines) == 5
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
