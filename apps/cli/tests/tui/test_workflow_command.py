"""/workflow in the app: list, run with the plan dialog, refusals, Esc, resume, cancel."""

from __future__ import annotations

import asyncio
from pathlib import Path

from cli.tui.screens.approval import ApprovalScreen
from cli.tui.widgets.transcript import NoticeEntry
from src.testing.daemon import data_home, serve
from workflows_plugin.testing import (
    AssembleVideo,
    Gate,
    GenerateImage,
    SlowTool,
    Speak,
    answer,
    reel_data,
    scenes,
    workflow,
)

from tests.tui.conftest import (
    AppFactory,
    ImagePluginFactory,
    WorkflowPluginFactory,
    choose,
    dialog,
    settled,
    type_and_send,
    until,
)

__all__ = ["data_home", "serve"]

RUN_GLOB = "workflows/reel/*"


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _make(make_app: AppFactory, workflow_plugins: WorkflowPluginFactory, script, *, extra=None, data=None, plugins=None, **kwargs):
    tools = extra if extra is not None else [GenerateImage(), Speak(), AssembleVideo()]
    wf = workflow(data or reel_data())
    app = make_app(
        script,
        tools=False,
        plugins=workflow_plugins({"reel": wf}, also=plugins),
        extra_tools=tools,
        **kwargs,
    )
    return app, tools


def _files(tmp_path: Path) -> list[str]:
    return sorted(p.name for p in tmp_path.glob(f"{RUN_GLOB}/*"))


async def test_workflow_lists_the_loaded_workflows(make_app: AppFactory, workflow_plugins: WorkflowPluginFactory, tmp_path: Path) -> None:
    app, _ = _make(make_app, workflow_plugins, [])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/workflow")
        await until(pilot, lambda: any("reel" in n for n in _notices(app)))
        assert any("make a reel" in n for n in _notices(app))


async def test_a_run_needs_a_known_workflow_and_an_input(make_app: AppFactory, workflow_plugins: WorkflowPluginFactory, tmp_path: Path) -> None:
    app, _ = _make(make_app, workflow_plugins, [])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/workflow run nope x")
        await until(pilot, lambda: any("no workflow named" in n for n in _notices(app)))
        await type_and_send(pilot, "/workflow bogus")
        await until(pilot, lambda: any("usage: /workflow" in n for n in _notices(app)))
        assert not app.host.workflow_active


def _slow(data):
    data["steps"].append({"id": "last", "kind": "tool", "tool": "slow", "args": {"path": "{folder}/slow.txt"}})
    return data


async def test_esc_stops_a_run_and_resume_finishes_it(make_app: AppFactory, workflow_plugins: WorkflowPluginFactory, tmp_path: Path) -> None:
    gate = Gate()
    app, _ = _make(make_app, workflow_plugins, [answer(scenes(1))], extra=[GenerateImage(), Speak(), AssembleVideo(), SlowTool(gate)], data=_slow(reel_data()))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/workflow run reel cats")
        await dialog(pilot)
        await choose(pilot, "once")
        await asyncio.wait_for(gate.reached.wait(), 5)
        await pilot.press("escape")
        await settled(app)  # the run ended and its outcome is applied
        assert any("interrupted" in n or "stopped" in n for n in _notices(app))
        assert not app.host.turn_active
        gate.release.set()
        await type_and_send(pilot, "/workflow resume")
        await dialog(pilot)
        await choose(pilot, "once")
        await until(pilot, lambda: any("finished" in n for n in _notices(app)))
        assert "slow.txt" in _files(tmp_path)


async def test_a_failed_run_is_resumed_after_the_fix(make_app: AppFactory, workflow_plugins: WorkflowPluginFactory, tmp_path: Path) -> None:
    failing = {"on": True}

    class FlakySpeak(Speak):
        async def prepare(self, args, ctx):
            if failing["on"] and args["path"].endswith("v2.wav"):
                args = {**args, "fail": True}
            return await super().prepare(args, ctx)

    app, _ = _make(make_app, workflow_plugins, [answer(scenes(2))], extra=[GenerateImage(), FlakySpeak(), AssembleVideo()])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/workflow run reel cats")
        await dialog(pilot)
        await choose(pilot, "once")
        await until(pilot, lambda: any("failed at voice 2/2" in n for n in _notices(app)))
        await settled(app)  # the run ended and its outcome is applied
        failing["on"] = False
        await type_and_send(pilot, "/workflow resume")
        await dialog(pilot)
        await choose(pilot, "once")
        await until(pilot, lambda: any("finished" in n for n in _notices(app)))
        assert "reel.mp4" in _files(tmp_path)


async def test_the_usage_line_names_the_input_as_optional() -> None:
    from workflows_plugin.plugin import WORKFLOW_USAGE

    assert "run <name> [input]" in WORKFLOW_USAGE
    assert "resume [id] [--redo <step>]" in WORKFLOW_USAGE


async def _finish_reel(pilot, app) -> None:
    await type_and_send(pilot, "/workflow run reel cats")
    await dialog(pilot)
    await choose(pilot, "once")
    await until(pilot, lambda: any("finished" in n for n in _notices(app)))
    await settled(app)  # the run ended and its outcome is applied


async def test_redo_flag_may_come_before_the_id(make_app: AppFactory, workflow_plugins: WorkflowPluginFactory, tmp_path: Path) -> None:
    app, _ = _make(make_app, workflow_plugins, [answer(scenes(1)), answer(scenes(1))])
    async with app.run_test() as pilot:
        await _finish_reel(pilot, app)
        run_id = next(tmp_path.glob(RUN_GLOB)).name
        await type_and_send(pilot, f"/workflow resume --redo story {run_id}")
        await until(pilot, lambda: any("nothing changed" in n for n in _notices(app)))


async def _held(pilot, app, gate: Gate) -> None:
    """Start a run whose last call waits at `gate`, and wait for it to be there."""
    await type_and_send(pilot, "/workflow run reel cats")
    await dialog(pilot)
    await choose(pilot, "once")
    await asyncio.wait_for(gate.reached.wait(), 5)


def _held_app(make_app: AppFactory, workflow_plugins: WorkflowPluginFactory, tmp_path: Path, gate: Gate, **kwargs):
    tools = [GenerateImage(), Speak(), AssembleVideo(), SlowTool(gate)]
    return _make(make_app, workflow_plugins, [answer(scenes(1))], extra=tools, data=_slow(reel_data()), **kwargs)


async def test_image_pull_is_refused_during_a_run_but_status_and_cancel_work(
    make_app: AppFactory, workflow_plugins: WorkflowPluginFactory, image_plugins: ImagePluginFactory, tmp_path: Path
) -> None:
    gate = Gate()
    plugins = image_plugins()
    puller = plugins.active[0][1].puller
    app, _ = _held_app(make_app, workflow_plugins, tmp_path, gate, plugins=plugins)
    async with app.run_test() as pilot:
        await _held(pilot, app, gate)
        await type_and_send(pilot, "/images pull")
        await until(pilot, lambda: any("workflow is running" in n and "/images" in n for n in _notices(app)))
        assert not puller.busy
        await type_and_send(pilot, "/images")
        await until(pilot, lambda: any("generate" in n and "missing" in n for n in _notices(app)))
        await type_and_send(pilot, "/images cancel")
        await until(pilot, lambda: any("no image pull is running" in n for n in _notices(app)))
        gate.release.set()
        await until(pilot, lambda: not app.host.workflow_active)


def _plan_screen(app) -> ApprovalScreen:
    screen = app.screen
    assert isinstance(screen, ApprovalScreen)
    return screen


async def test_the_plan_dialog_lists_at_most_forty_calls(make_app: AppFactory, workflow_plugins: WorkflowPluginFactory, tmp_path: Path) -> None:
    data = reel_data()
    data["steps"][0]["schema"] = {**data["steps"][0]["schema"]}
    data["steps"][0]["schema"]["properties"] = {
        "scenes": {**data["steps"][0]["schema"]["properties"]["scenes"], "maxItems": 30}
    }
    app, _ = _make(make_app, workflow_plugins, [answer(scenes(21))], data=data)  # 21 images + 21 voices + 1 video = 43 calls
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/workflow run reel cats")
        await dialog(pilot)
        preview = _plan_screen(app).request.preview
        assert preview is not None
        lines = preview.body.splitlines()
        listed = [ln for ln in lines if ln.startswith(("pic/", "voice/", "video"))]
        assert len(listed) == 40
        assert lines[-1] == "and 3 more calls"
        await choose(pilot, "deny")
        await pilot.press("enter")


async def test_esc_during_a_call_says_resume_continues_the_run(make_app: AppFactory, workflow_plugins: WorkflowPluginFactory, tmp_path: Path) -> None:
    gate = Gate()
    app, _ = _held_app(make_app, workflow_plugins, tmp_path, gate)
    async with app.run_test() as pilot:
        await _held(pilot, app, gate)
        await pilot.press("escape")
        await settled(app)  # the run ended and its outcome is applied
        assert any("/workflow resume continues" in n for n in _notices(app))
        assert not any("nothing was saved" in n for n in _notices(app))


async def test_workflow_is_a_plugin_command_in_help_and_not_a_builtin(
    make_app: AppFactory, workflow_plugins: WorkflowPluginFactory
) -> None:
    from cli.tui.app import HELP
    from evals.tasks import RESERVED
    from src.commands.builtins import BUILTINS

    assert "workflow" not in RESERVED and "workflow" not in BUILTINS and "/workflow" not in HELP
    app, _ = _make(make_app, workflow_plugins, [])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/help")
        await until(
            pilot,
            lambda: any(
                "Plugin commands:" in n and "/workflow (workflows): run a workflow (list, run, resume, cancel)" in n
                for n in _notices(app)
            ),
        )


async def test_a_switched_off_workflows_plugin_is_an_unknown_command_and_off_in_plugins(
    make_app: AppFactory, workflow_plugins: WorkflowPluginFactory
) -> None:
    app = make_app(plugins=workflow_plugins({"reel": workflow(reel_data())}, off=True))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/workflow")
        await until(pilot, lambda: any("Unknown command: /workflow" in n for n in _notices(app)))
        await type_and_send(pilot, "/plugins")
        await until(pilot, lambda: any("workflows (installed) off: settings" in n for n in _notices(app)))


async def test_a_run_is_refused_in_plan_mode(make_app: AppFactory, workflow_plugins: WorkflowPluginFactory) -> None:
    app, _ = _make(make_app, workflow_plugins, [])
    async with app.run_test() as pilot:
        await pilot.press("tab", "tab")  # BUILD -> EDITS -> PLAN
        await type_and_send(pilot, "/workflow run reel x")
        await until(pilot, lambda: any("workflows need build or edits mode" in n for n in _notices(app)))
        assert not app.host.workflow_active


def test_the_installed_plugin_is_named_for_shared_mode() -> None:
    from cli.tui import installed_command_names
    from workflows_plugin.plugin import WorkflowsPlugin

    assert installed_command_names([(None, WorkflowsPlugin())]) == frozenset({"workflow"})


async def test_shared_client_refuses_workflow(serve) -> None:
    from cli.tui.app import AgentApp
    from cli.tui.remote import NOT_SHARED, RemotePort

    from tests.tui.test_shared_mode import _open

    served = await serve()
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"), plugin_command_names=frozenset({"workflow"}))
    async with app.run_test() as pilot:
        await _open(app, pilot)
        await type_and_send(pilot, "/workflow")
        await until(pilot, lambda: any(NOT_SHARED in t for t in _notices(app)))
