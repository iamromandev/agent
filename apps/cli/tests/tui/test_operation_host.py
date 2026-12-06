"""Plugin operations in the app: the claim, the status line, undo, Esc and quit, failures and `--shared`."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cli.tui.app import AgentApp
from cli.tui.remote import NOT_SHARED, RemotePort
from cli.tui.widgets.chat_input import ChatInput
from cli.tui.widgets.status import StatusBar
from cli.tui.widgets.transcript import NoticeEntry
from sdk.operations import Operation
from sdk.plugins import PluginCommand
from sdk.provider import Done, TextDelta, ToolCall
from sdk.testing.helpers import assert_all_gone
from src.plugins import LoadedCommand, PluginRow, Plugins
from src.testing.daemon import data_home, serve
from src.testing.fakes import Gate
from src.testing.helpers import wait_for_pids

from tests.tui.conftest import AppFactory, WorkflowPluginFactory, choose, reached, settled, type_and_send, until
from tests.tui.test_shared_mode import _open

__all__ = ["data_home", "serve"]

BUSY = "stub is busy \x1b(plugin text)"


def _notices(app: AgentApp) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _has(app: AgentApp, text: str) -> bool:
    return any(text in n for n in _notices(app))


class Stub:
    """A plugin whose `go <mode>` command starts an operation; the tests steer it through the mode."""

    name = "stub"

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace
        self.release = asyncio.Event()
        self.cancelled = False
        self.host: Any = None
        self.started: list[str | None] = []
        self.results: list[Any] = []
        self.ran: list[str] = []
        self.busy_text: str | None = None

    async def go(self, text: str, host: Any) -> None:
        self.host = host

        async def job(op: Operation) -> None:
            try:
                await self.run(text, op, host)
            except asyncio.CancelledError:
                self.cancelled = True
                raise

        reason = host.start_operation(job, label="stub", busy=BUSY)
        self.started.append(reason)
        if reason is not None:
            await host.notice("warn", reason)
        elif text == "cancel-now":
            assert host.cancel_operation()  # before the worker's first line runs

    async def run(self, mode: str, op: Operation, host: Any) -> None:
        self.ran.append(mode)
        if mode == "wait":
            op.status("stub \x1btext")
            await self.release.wait()
        elif mode == "boom":
            raise ValueError("bad\x1b")
        elif mode == "write":
            async with op.unit("/stub write") as unit:
                unit.keep = False
                assert await op.approve("write a.txt", "plan", ["w1"])
                unit.keep = True
                self.results.append(await op.call(ToolCall("w1", "write", {"path": "a.txt", "content": "x"}), lambda t: None))
        elif mode == "nothing":
            async with op.unit("/stub nothing") as unit:
                unit.keep = False
        elif mode == "sleep":
            assert await op.approve("sleep", "plan", ["b1"])
            command = f"sleep 1000 & echo $! > {self.workspace}/child; echo $$ > {self.workspace}/pid; wait"
            await op.call(ToolCall("b1", "bash", {"command": command}), lambda t: None)
        elif mode == "cancel-self":
            assert host.cancel_operation()
            await asyncio.sleep(10)

    async def cancel(self, text: str, host: Any) -> None:
        await host.notice("info", f"cancel={host.cancel_operation()}")

    def plugins(self) -> Plugins:
        specs = [PluginCommand("go", "starts", self.go), PluginCommand("stop", "cancels", self.cancel)]
        return Plugins(
            (PluginRow("stub", "installed", "loaded", (), tuple(s.name for s in specs)),),
            commands=tuple(LoadedCommand("stub", s) for s in specs),
            active=(("stub", self),),
        )

    def busy(self) -> str | None:
        return self.busy_text


def _make(make_app: AppFactory, tmp_path: Path) -> tuple[AgentApp, Stub]:
    stub = Stub(tmp_path)
    return make_app(plugins=stub.plugins()), stub


def _idle(app: AgentApp) -> bool:
    return not app.host.turn_active and not app.host.workflow_active and app.query_one(StatusBar).operation == ""


async def test_a_running_operation_refuses_messages_and_shows_its_status(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: the claim not taken (a message starts a turn) or the status/busy line not escaped or never cleared.
    app, stub = _make(make_app, tmp_path)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/go wait")
        status = app.query_one(StatusBar)
        await until(pilot, lambda: status.operation != "")
        assert status.operation == "stub \\x1btext" and "◐ stub \\x1btext · 0:0" in status.line
        assert app.host.workflow_active and app.host.turn_active

        await type_and_send(pilot, "hello")
        await until(pilot, lambda: _has(app, "stub is busy \\x1b(plugin text)"))
        assert app.agent.history == []

        stub.release.set()
        await until(pilot, lambda: _idle(app))


async def test_a_second_start_is_refused_and_cancel_with_none_is_false(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: two operations at once, or `cancel_operation` claiming it cancelled something when nothing ran.
    app, stub = _make(make_app, tmp_path)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/stop")
        await until(pilot, lambda: _has(app, "cancel=False"))
        await type_and_send(pilot, "/go wait")
        await until(pilot, lambda: app.host.workflow_active)
        app.query_one(ChatInput).clear()
        await type_and_send(pilot, "/go wait")
        await until(pilot, lambda: len(stub.started) == 2)
        assert stub.started[1] is not None and stub.started[1].startswith("stub is busy")
        stub.release.set()
        await until(pilot, lambda: _idle(app))


async def test_undo_removes_what_the_operation_wrote_and_gives_back_its_prompt(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: the operation's writes not in one undo unit, or /undo not putting back the plugin's prompt.
    app, stub = _make(make_app, tmp_path)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/go write")
        await choose(pilot, "once")  # the plan; the listed call then runs without a dialog of its own
        await until(pilot, lambda: bool(stub.results))
        assert not stub.results[0].is_error and (tmp_path / "a.txt").read_text() == "x"
        await settled(app)

        await type_and_send(pilot, "/undo")
        await until(pilot, lambda: app.query_one(ChatInput).text == "/stub write")
        assert not (tmp_path / "a.txt").exists()


async def test_an_operation_that_changed_nothing_leaves_no_undo_unit(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: `keep = False` ignored, leaving an empty unit for /undo.
    app, _ = _make(make_app, tmp_path)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/go nothing")
        await settled(app)
        await type_and_send(pilot, "/undo")
        await until(pilot, lambda: _has(app, "Nothing to undo"))


async def test_esc_kills_the_tool_group_and_releases_everything(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: Esc leaving the tool's process group alive, the job not seeing the cancel, or the claim/status stuck.
    app, stub = _make(make_app, tmp_path)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/go sleep")
        await choose(pilot, "once")
        pids = await wait_for_pids(tmp_path / "pid", tmp_path / "child")
        await pilot.press("escape")
        await settled(app)
        await assert_all_gone(*pids)
        assert stub.cancelled
        await until(pilot, lambda: _idle(app))


async def test_quitting_kills_the_tool_group(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: a running operation's tool surviving the app.
    app, stub = _make(make_app, tmp_path)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/go sleep")
        await choose(pilot, "once")
        pids = await wait_for_pids(tmp_path / "pid", tmp_path / "child")
        await type_and_send(pilot, "/quit")
    await assert_all_gone(*pids)
    assert stub.cancelled


async def test_the_plugin_can_cancel_its_own_operation(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: `cancel_operation` not reaching the worker.
    app, stub = _make(make_app, tmp_path)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/go cancel-self")
        await until(pilot, lambda: stub.cancelled)
        await until(pilot, lambda: _idle(app))


async def test_a_cancel_before_the_job_starts_releases_the_claim(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: cancelling the worker before its first line leaves the turn claim held forever.
    app, stub = _make(make_app, tmp_path)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/go cancel-now")
        await settled(app)
        await until(pilot, lambda: _idle(app))
        assert stub.ran == []
        await type_and_send(pilot, "/go nothing")
        await until(pilot, lambda: stub.ran == ["nothing"])


async def test_a_stale_handle_after_an_early_cancel_does_not_interrupt_a_later_turn(
    make_app: AppFactory, tmp_path: Path
) -> None:
    # Bug caught: the dead worker's handle kept, so a later cancel kills the user's normal turn.
    gate = Gate()
    stub = Stub(tmp_path)
    app = make_app([[gate, TextDelta("fine"), Done(1, 1)]], plugins=stub.plugins())
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/go cancel-now")
        await settled(app)
        await until(pilot, lambda: _idle(app))
        await type_and_send(pilot, "/stop")
        await until(pilot, lambda: _has(app, "cancel=False"))

        await type_and_send(pilot, "hello")
        await reached(gate)
        assert app.host.turn_active
        await type_and_send(pilot, "/stop")
        await until(pilot, lambda: sum("cancel=False" in n for n in _notices(app)) == 2)
        assert app.host.turn_active
        gate.release.set()
        await until(pilot, lambda: _idle(app))
        assert not _has(app, "interrupted")
        assert any(m.content == "fine" for m in app.agent.history)


async def test_start_operation_is_refused_while_the_app_quits(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: the claim taken during shutdown.
    app, _ = _make(make_app, tmp_path)
    async with app.run_test():
        await settled(app)
        assert app._operation_refusal("stub", BUSY) is None
        app._shutting_down = True
        try:
            assert app._operation_refusal("stub", BUSY) is not None
        finally:
            app._shutting_down = False


async def test_a_raising_job_is_one_warning_and_releases_the_claim(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: a failing job leaving the turn claim held, or its text unescaped.
    app, stub = _make(make_app, tmp_path)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/go boom")
        await until(pilot, lambda: _has(app, "plugin stub: go failed: ValueError: bad\\x1b"))
        await until(pilot, lambda: _idle(app))
        await type_and_send(pilot, "/go nothing")
        await settled(app)
        assert stub.started == [None, None]


async def test_start_operation_is_refused_in_shared_mode(serve: Callable[..., Any]) -> None:
    # Bug caught: an operation started on a client whose session lives in the daemon.
    served = await serve()
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with app.run_test() as pilot:
        await _open(app, pilot)
        from cli.tui.app import _PluginHost

        async def job(op: Operation) -> None:
            raise AssertionError("must not run")

        assert _PluginHost(app, "stub", "go").start_operation(job, label="stub", busy="b") == NOT_SHARED


async def test_the_workflow_cancel_cannot_cancel_another_plugins_operation(
    make_app: AppFactory, workflow_plugins: WorkflowPluginFactory, tmp_path: Path
) -> None:
    # Bug caught: `_cancel_operation` ignoring the plugin, so /workflow cancel stops the stub's operation.
    stub = Stub(tmp_path)
    app = make_app(plugins=workflow_plugins({}, also=stub.plugins()))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/go wait")
        await until(pilot, lambda: stub.ran == ["wait"])
        await type_and_send(pilot, "/workflow cancel")
        await until(pilot, lambda: _has(app, "no workflow is running"))
        assert not stub.cancelled and not _idle(app)
        stub.release.set()
        await until(pilot, lambda: _idle(app))
        assert not stub.cancelled


async def test_a_bad_workflow_name_gets_the_busy_line_while_an_operation_runs(
    make_app: AppFactory, workflow_plugins: WorkflowPluginFactory, tmp_path: Path
) -> None:
    # Bug caught: the name lookup answering before the busy refusal.
    stub = Stub(tmp_path)
    app = make_app(plugins=workflow_plugins({}, also=stub.plugins()))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/go wait")
        await until(pilot, lambda: stub.ran == ["wait"])
        await type_and_send(pilot, "/workflow run nosuch")
        await until(pilot, lambda: _has(app, "stub is busy") or _has(app, "workflow is running"))
        assert not _has(app, "no workflow named")
        stub.release.set()
        await until(pilot, lambda: _idle(app))


async def test_a_bad_workflow_name_gets_a_plugins_busy_line(
    make_app: AppFactory, workflow_plugins: WorkflowPluginFactory, tmp_path: Path
) -> None:
    # Bug caught: the name lookup answering before a plugin's `busy()` (an image pull).
    stub = Stub(tmp_path)
    stub.busy_text = "pull is running"
    app = make_app(plugins=workflow_plugins({}, also=stub.plugins()))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/workflow run nosuch")
        await until(pilot, lambda: _has(app, "pull is running"))
        assert not _has(app, "no workflow named")
