"""The plugin: loading by source and marker, the trust items, and the `/workflow` command through a fake host."""

from __future__ import annotations

import json
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from runner_helpers import FOLDER, NOW, RUN, build
from sdk.guardrails.setup import Guardrails
from sdk.operations import Operation
from sdk.plugins import PluginContext

from workflows_plugin.main import PLAN_MODE, WORKFLOW_RUNNING, WORKFLOW_USAGE, WorkflowsPlugin, parse_resume
from workflows_plugin.runs.timings import TimingStore
from workflows_plugin.testing import answer, reel_data, scenes, workflow

FIXTURE = Path(__file__).parent / "fixtures" / "manifest_failed_run.json"


def _put(folder: Path, name: str, data: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(data))


def _ctx(root: Path, *, global_active: bool = True, warnings: list[str] | None = None) -> PluginContext:
    return PluginContext(
        None, Guardrails.off(root), root, warn=(warnings.append if warnings is not None else (lambda _: None)),
        global_active=lambda: global_active,
    )


@pytest.fixture
def config() -> Path:
    """The global workflows folder of this test (`XDG_CONFIG_HOME` is the conftest's own)."""
    return Path(os.environ["XDG_CONFIG_HOME"]) / "agent" / "workflows"


def test_loads_builtin_global_and_project_recipes_and_offers_no_tool(tmp_path: Path, config: Path) -> None:
    root = tmp_path / "ws"
    _put(config, "mine", reel_data())
    _put(root / ".agent" / "workflows", "local", reel_data())
    plugin = WorkflowsPlugin()

    assert plugin.tool_types() == () and plugin.tools(_ctx(root)) == []

    assert {n: w.source for n, w in plugin.workflows.items.items()} == {
        "reel": "builtin", "mine": "global", "local": "project"
    }


def test_a_held_global_config_loads_no_global_recipe_and_says_so(tmp_path: Path, config: Path) -> None:
    root = tmp_path / "ws"
    _put(config, "mine", reel_data())
    warnings: list[str] = []
    plugin = WorkflowsPlugin()

    plugin.tools(_ctx(root, global_active=False, warnings=warnings))

    assert "mine" not in plugin.workflows.items and "reel" in plugin.workflows.items
    assert warnings == [
        "global config held until trusted: 1 global workflow not loaded; it returns at the next launch after you trust it"
    ]


def test_trust_items_are_the_global_recipes_only(tmp_path: Path, config: Path) -> None:
    plugin = WorkflowsPlugin()
    assert plugin.trust_needs(None, None, tmp_path) is None  # no global folder

    _put(config, "mine", reel_data())
    _put(config, "other", reel_data())
    (config / "bad.json").write_text("{")
    needs = plugin.trust_needs({"x": 1}, {"permissions": {"allow": ["bash"]}}, tmp_path)

    assert needs is not None and needs.project is None and needs.evidence == b""
    assert needs.global_items is not None
    assert needs.global_items.lines == ("workflow mine", "workflow other")
    assert needs.global_items.noun == ("workflow", "workflows")
    assert needs.global_items.next_launch is True


def test_resume_arguments() -> None:
    assert parse_resume([]) == (None, None)
    assert parse_resume(["--redo", "story", "abc"]) == ("abc", "story")
    assert parse_resume(["a", "b"]) is None and parse_resume(["--redo"]) is None


class Host:
    """A `CommandHost` that records notices and keeps the operation it was asked to start."""

    def __init__(self, *, plan: bool = False, refusal: str | None = None, start_refusal: str | None = None) -> None:
        self.notices: list[tuple[str, str]] = []
        self.started: list[tuple[Callable[[Operation], Awaitable[None]], str, str]] = []
        self.cancelled = 0
        self.running = False
        self._plan, self._refusal, self._start_refusal = plan, refusal, start_refusal

    async def notice(self, level: str, text: str) -> None:
        self.notices.append((level, text))

    def start(self, job: Callable[[], Awaitable[None]]) -> bool:
        return False

    def status(self, text: str | None) -> None: ...

    def turn_active(self) -> bool:
        return self.running

    def workflow_active(self) -> bool:
        return self.running

    def refusal(self, command: str) -> str | None:
        return self._refusal

    def plan_mode(self) -> bool:
        return self._plan

    def start_operation(self, job: Callable[[Operation], Awaitable[None]], *, label: str, busy: str) -> str | None:
        if self._start_refusal:
            return self._start_refusal
        self.started.append((job, label, busy))
        return None

    def cancel_operation(self) -> bool:
        self.cancelled += 1
        return self.running


def _plugin(tmp_path: Path, **kwargs: Any) -> tuple[WorkflowsPlugin, Callable[[str, Host], Awaitable[None]]]:
    plugin = WorkflowsPlugin(**kwargs)
    plugin.tools(_ctx(tmp_path))
    (command,) = plugin.commands()
    assert command.name == "workflow" and command.help == "run a workflow (list, run, resume, cancel)"
    return plugin, command.run  # type: ignore[return-value]


async def test_the_command_lists_and_reports_usage_and_unknown_names(tmp_path: Path) -> None:
    _, run = _plugin(tmp_path)
    host = Host()

    await run("", host)
    await run("run nope x", host)
    await run("bogus", host)
    await run("cancel", host)

    assert host.notices[0][0] == "info" and "reel (builtin): " in host.notices[0][1]
    assert host.notices[1:] == [
        ("warn", "no workflow named 'nope' (/workflow lists them)"),
        ("warn", WORKFLOW_USAGE),
        ("info", "no workflow is running"),
    ]
    assert host.started == []


async def test_refusals_come_before_an_operation_starts(tmp_path: Path) -> None:
    _, run = _plugin(tmp_path)
    for host, text in (
        (Host(refusal="busy — press Esc to interrupt, then /workflow"), "busy — press Esc to interrupt, then /workflow"),
        (Host(plan=True), PLAN_MODE),
        (Host(start_refusal="an image pull is running"), "an image pull is running"),
    ):
        await run("run reel cats", host)
        assert host.notices == [("warn", text)] and host.started == []


async def test_a_running_operation_is_refused_by_the_host_not_by_a_second_busy_line(tmp_path: Path) -> None:
    _, run = _plugin(tmp_path)
    host = Host(refusal="busy — press Esc to interrupt, then /workflow", start_refusal=WORKFLOW_RUNNING)
    host.running = True

    await run("run reel cats", host)

    assert host.notices == [("warn", WORKFLOW_RUNNING)]
    await run("cancel", host)
    assert host.cancelled == 1 and len(host.notices) == 1


async def test_run_starts_one_operation_that_runs_the_workflow_and_resume_finishes_a_saved_run(tmp_path: Path) -> None:
    env = build(tmp_path, [answer(scenes(2))])
    env.voice.fail_on = {f"{FOLDER}/v2.wav"}
    _, run = _plugin(tmp_path, workflows=_only(workflow()), index=env.index, timings=TimingStore(None), now=lambda: NOW)
    host = Host()
    await run("run reel cats", host)
    ((job, label, busy),) = host.started
    assert (label, busy) == ("workflow", WORKFLOW_RUNNING)
    op = env.op()
    await job(op)
    assert op.lines[-1][0] == "warn" and "failed at voice 2/2" in op.lines[-1][1]

    env.voice.fail_on = set()
    await run("resume", host)
    op2 = env.op()
    await host.started[1][0](op2)
    assert op2.lines[-1] == ("info", f"workflow reel finished: 2 calls, files in {FOLDER}")


def _only(wf: Any) -> Any:
    from workflows_plugin.recipes.loader import Workflows

    return Workflows({wf.name: wf}, [])


async def test_a_manifest_written_by_the_engine_before_the_move_still_resumes(tmp_path: Path) -> None:
    """`manifest.json` is byte-for-byte what the in-engine runner wrote for a run that failed at voice 2/2."""
    env = build(tmp_path, [])
    folder = env.run_folder
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_bytes(FIXTURE.read_bytes())
    for name, text in (("s1.png", "p1"), ("s2.png", "p2"), ("v1.wav", "n1")):
        (folder / name).write_text(text)
    env.index.record(RUN, "reel", f"workflows/reel/{RUN}", "failed")

    result = await env.runner.resume(lambda name: workflow() if name == "reel" else None, None, env.op())

    assert result.ok, result.line
    assert sorted(p.name for p in folder.iterdir()) == ["manifest.json", "reel.mp4", "s1.png", "s2.png", "v1.wav", "v2.wav"]
    assert env.ops[0].plans[0][1].startswith("2 calls: 1 speak, 1 assemble_video")  # only voice 2 and the video are left
