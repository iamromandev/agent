"""/workflow in the app: list, run with the plan dialog, refusals, Esc, resume, cancel."""

from __future__ import annotations

import asyncio
from pathlib import Path

from engine.testing.daemon import data_home, serve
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

from cli.tui.widgets.transcript import NoticeEntry
from tests.tui.conftest import (
    AppFactory,
    ImagePluginFactory,
    WorkflowPluginFactory,
    choose,
    dialog,
    type_and_send,
    until,
)

__all__ = ["data_home", "serve"]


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


def _slow(data):
    data["steps"].append({"id": "last", "kind": "tool", "tool": "slow", "args": {"path": "{folder}/slow.txt"}})
    return data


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


async def test_a_run_is_refused_in_plan_mode(make_app: AppFactory, workflow_plugins: WorkflowPluginFactory) -> None:
    app, _ = _make(make_app, workflow_plugins, [])
    async with app.run_test() as pilot:
        await pilot.press("tab", "tab")  # BUILD -> EDITS -> PLAN
        await type_and_send(pilot, "/workflow run reel x")
        await until(pilot, lambda: any("workflows need build or edits mode" in n for n in _notices(app)))
        assert not app.host.workflow_active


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
